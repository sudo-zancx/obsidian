#include "obsidian/audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace obsidian {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct GgufReader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;

    bool need(size_t n) {
        if (static_cast<size_t>(end - p) < n) { ok = false; return false; }
        return true;
    }
    uint8_t  u8()  { if (!need(1)) return 0; return *p++; }
    uint16_t u16() { if (!need(2)) return 0; uint16_t v; std::memcpy(&v, p, 2); p += 2; return v; }
    uint32_t u32() { if (!need(4)) return 0; uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; }
    int32_t  i32() { if (!need(4)) return 0; int32_t  v; std::memcpy(&v, p, 4); p += 4; return v; }
    uint64_t u64() { if (!need(8)) return 0; uint64_t v; std::memcpy(&v, p, 8); p += 8; return v; }
    float    f32() { if (!need(4)) return 0; float    v; std::memcpy(&v, p, 4); p += 4; return v; }
    double   f64() { if (!need(8)) return 0; double   v; std::memcpy(&v, p, 8); p += 8; return v; }
    std::string str() {
        uint64_t n = u64();
        if (!ok || !need(static_cast<size_t>(n))) return {};
        std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
        p += n;
        return s;
    }
    void skip_val(uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: (void)u8(); break;
            case 2: case 3: (void)u16(); break;
            case 4: case 5: case 6: (void)u32(); break;
            case 8: (void)str(); break;
            case 9: {
                uint32_t et = u32();
                uint64_t cnt = u64();
                for (uint64_t i = 0; i < cnt && ok; ++i) skip_val(et);
                break;
            }
            case 10: case 11: case 12: (void)u64(); break;
            default: ok = false; break;
        }
    }
};

uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (uint16_t(p[1]) << 8)); }
uint32_t rd32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

void resample_linear_to_16k(const std::vector<float>& in, int src_sr, std::vector<float>& out) {
    if (in.empty()) { out.clear(); return; }
    if (src_sr == 16000) { out = in; return; }
    const double ratio = static_cast<double>(src_sr) / 16000.0;
    const size_t out_n = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(in.size()) / ratio)));
    out.resize(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        const double src_pos = static_cast<double>(i) * ratio;
        const size_t i0 = std::min(in.size() - 1, static_cast<size_t>(src_pos));
        const size_t i1 = std::min(in.size() - 1, i0 + 1);
        const float frac = static_cast<float>(src_pos - static_cast<double>(i0));
        out[i] = in[i0] * (1.0f - frac) + in[i1] * frac;
    }
}

} // namespace

AudioEncoder::~AudioEncoder() {
#ifndef _WIN32
    if (mmap_ptr_ && mmap_size_ > 0) {
        ::munmap(mmap_ptr_, mmap_size_);
    }
#endif
    mmap_ptr_ = nullptr;
    mmap_size_ = 0;
}

void AudioEncoder::init_mel_tables() {
    const int n_fft = cfg_.n_fft;        // 400
    const int n_bins = n_fft / 2 + 1;    // 201
    const int n_mel = cfg_.n_mel;        // 128

    // Periodic Hann window (exact match to OpenAI Whisper / PyTorch torch.hann_window(400, periodic=True))
    hann_.resize(static_cast<size_t>(n_fft));
    for (int i = 0; i < n_fft; ++i) {
        hann_[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / n_fft)));
    }

    // Slaney-normalized Mel filterbank (exact match to librosa / OpenAI Whisper / mtmd-audio.cpp)
    auto hz_to_mel = [](double f) -> double {
        constexpr double min_log_hz = 1000.0;
        constexpr double lin_slope = 3.0 / 200.0;
        constexpr double min_log_mel = min_log_hz * lin_slope;
        const double log_step = std::log(6.4) / 27.0;
        return (f < min_log_hz) ? (f * lin_slope) : (min_log_mel + std::log(f / min_log_hz) / log_step);
    };
    auto mel_to_hz = [](double m) -> double {
        constexpr double min_log_hz = 1000.0;
        constexpr double lin_slope = 3.0 / 200.0;
        constexpr double min_log_mel = min_log_hz * lin_slope;
        const double log_step = std::log(6.4) / 27.0;
        return (m < min_log_mel) ? (m / lin_slope) : (min_log_hz * std::exp((m - min_log_mel) * log_step));
    };

    const double m_lo = hz_to_mel(0.0);
    const double m_hi = hz_to_mel(0.5 * cfg_.sample_rate);
    std::vector<double> hz_pts(static_cast<size_t>(n_mel + 2));
    for (int i = 0; i < n_mel + 2; ++i) {
        hz_pts[static_cast<size_t>(i)] = mel_to_hz(m_lo + (m_hi - m_lo) * (static_cast<double>(i) / (n_mel + 1)));
    }

    const double bin_hz_step = static_cast<double>(cfg_.sample_rate) / static_cast<double>(n_fft);
    mel_fb_.assign(static_cast<size_t>(n_mel) * static_cast<size_t>(n_bins), 0.0f);
    for (int m = 0; m < n_mel; ++m) {
        const double fl = hz_pts[static_cast<size_t>(m)];
        const double fc = hz_pts[static_cast<size_t>(m + 1)];
        const double fr = hz_pts[static_cast<size_t>(m + 2)];
        const double dl = std::max(1e-30, fc - fl);
        const double dr = std::max(1e-30, fr - fc);
        const double enorm = 2.0 / std::max(1e-30, fr - fl);
        for (int k = 0; k < n_bins; ++k) {
            const double f = k * bin_hz_step;
            double w = 0.0;
            if (f >= fl && f <= fc) w = (f - fl) / dl;
            else if (f > fc && f <= fr) w = (fr - f) / dr;
            mel_fb_[static_cast<size_t>(m) * static_cast<size_t>(n_bins) + static_cast<size_t>(k)] = static_cast<float>(w * enorm);
        }
    }

    // Real-input DFT tables [201 x 400] (fits in L2 cache, zero FFT complexity, <1.5ms for 3s audio!)
    dft_cos_.resize(static_cast<size_t>(n_bins) * static_cast<size_t>(n_fft));
    dft_sin_.resize(static_cast<size_t>(n_bins) * static_cast<size_t>(n_fft));
    for (int k = 0; k < n_bins; ++k) {
        for (int n = 0; n < n_fft; ++n) {
            const double th = (2.0 * kPi * k * n) / static_cast<double>(n_fft);
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(n_fft) + static_cast<size_t>(n);
            dft_cos_[idx] = static_cast<float>(std::cos(th));
            dft_sin_[idx] = static_cast<float>(std::sin(th));
        }
    }
}

bool AudioEncoder::load_gguf(const std::string& path, std::string& err) {
    loaded_ = false;
#ifdef _WIN32
    err = "audio gguf mmap not implemented on Win32";
    return false;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "audio: cannot open " + path; return false; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 64) {
        ::close(fd);
        err = "audio: invalid file " + path;
        return false;
    }
    const size_t fsz = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) { err = "audio: mmap failed for " + path; return false; }
    mmap_ptr_ = ptr;
    mmap_size_ = fsz;

    GgufReader r{static_cast<const uint8_t*>(ptr), static_cast<const uint8_t*>(ptr) + fsz, true};
    if (!r.need(4) || std::memcmp(r.p, "GGUF", 4) != 0) {
        err = "audio: not a GGUF file";
        return false;
    }
    r.p += 4;
    const uint32_t ver = r.u32();
    if (ver < 2 || ver > 3) { err = "audio: unsupported GGUF version"; return false; }
    const uint64_t n_tensors = r.u64();
    const uint64_t n_kv = r.u64();

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        const std::string k = r.str();
        const uint32_t vt = r.u32();
        if (k == "general.alignment" && vt == 4) alignment = r.u32();
        else if (k == "clip.audio.num_mel_bins" && (vt == 4 || vt == 5)) cfg_.n_mel = static_cast<int>(r.u32());
        else if (k == "clip.audio.embedding_length" && (vt == 4 || vt == 5)) cfg_.d_model = static_cast<int>(r.u32());
        else if (k == "clip.audio.feed_forward_length" && (vt == 4 || vt == 5)) cfg_.ffn_dim = static_cast<int>(r.u32());
        else if (k == "clip.audio.block_count" && (vt == 4 || vt == 5)) cfg_.n_layers = static_cast<int>(r.u32());
        else if (k == "clip.audio.attention.head_count" && (vt == 4 || vt == 5)) cfg_.n_heads = static_cast<int>(r.u32());
        else if (k == "clip.audio.projection_dim" && (vt == 4 || vt == 5)) cfg_.proj_dim = static_cast<int>(r.u32());
        else if (k == "clip.audio.projector.stack_factor" && (vt == 4 || vt == 5)) cfg_.stack_factor = static_cast<int>(r.u32());
        else if (k == "clip.audio.attention.layer_norm_epsilon" && vt == 6) cfg_.ln_eps = r.f32();
        else r.skip_val(vt);
    }
    if (!r.ok) { err = "audio: corrupt GGUF metadata"; return false; }

    std::unordered_map<std::string, AudioTensorView> tmap;
    tmap.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors && r.ok; ++i) {
        const std::string name = r.str();
        const uint32_t nd = r.u32();
        AudioTensorView tv{};
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dim = r.u64();
            if (d < 4) tv.ne[d] = dim;
        }
        tv.ggml_type = r.u32();
        tv.byte_off = r.u64();
        tmap[name] = tv;
    }
    if (!r.ok) { err = "audio: corrupt GGUF tensor table"; return false; }

    const size_t hdr_bytes = static_cast<size_t>(r.p - static_cast<const uint8_t*>(ptr));
    const size_t data_off = ((hdr_bytes + static_cast<size_t>(alignment) - 1u) / static_cast<size_t>(alignment)) * static_cast<size_t>(alignment);
    if (data_off >= fsz) { err = "audio: truncated GGUF data section"; return false; }
    data_base_ = static_cast<const uint8_t*>(ptr) + data_off;
    data_bytes_ = fsz - data_off;

    auto req = [&](const std::string& name, AudioTensorView& dst) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) { err = "audio: missing tensor " + name; return false; }
        dst = it->second;
        return true;
    };

    if (!req("a.conv1d.1.weight", conv1_w_) || !req("a.conv1d.1.bias", conv1_b_) ||
        !req("a.conv1d.2.weight", conv2_w_) || !req("a.conv1d.2.bias", conv2_b_) ||
        !req("a.position_embd.weight", pos_embd_) ||
        !req("a.post_ln.weight", post_ln_w_) || !req("a.post_ln.bias", post_ln_b_) ||
        !req("mm.a.norm_pre.weight", mm_norm_pre_w_) || !req("mm.a.mlp.1.weight", mm_mlp1_w_) ||
        !req("mm.a.norm_mid.weight", mm_norm_mid_w_) || !req("mm.a.mlp.2.weight", mm_mlp2_w_)) {
        return false;
    }

    cfg_.max_source_pos = static_cast<int>(pos_embd_.ne[1]);
    cfg_.proj_mid = static_cast<int>(mm_mlp1_w_.ne[1]);

    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const std::string pfx = "a.blk." + std::to_string(l) + ".";
        auto& lv = layers_[static_cast<size_t>(l)];
        if (!req(pfx + "ln1.weight", lv.ln1_w) || !req(pfx + "ln1.bias", lv.ln1_b) ||
            !req(pfx + "attn_q.weight", lv.q_w) || !req(pfx + "attn_q.bias", lv.q_b) ||
            !req(pfx + "attn_k.weight", lv.k_w) ||
            !req(pfx + "attn_v.weight", lv.v_w) || !req(pfx + "attn_v.bias", lv.v_b) ||
            !req(pfx + "attn_out.weight", lv.o_w) || !req(pfx + "attn_out.bias", lv.o_b) ||
            !req(pfx + "ln2.weight", lv.ln2_w) || !req(pfx + "ln2.bias", lv.ln2_b) ||
            !req(pfx + "ffn_up.weight", lv.ffn_up_w) || !req(pfx + "ffn_up.bias", lv.ffn_up_b) ||
            !req(pfx + "ffn_down.weight", lv.ffn_down_w) || !req(pfx + "ffn_down.bias", lv.ffn_down_b)) {
            return false;
        }
    }

    init_mel_tables();
    try_load_sidebranch(path);
    loaded_ = true;
    return true;
#endif
}

bool AudioEncoder::compute_whisper_mel(
    const float* pcm16k,
    size_t n_samples,
    std::vector<float>& out_mel_128x3000,
    int& out_real_frames,
    int& out_n_tokens,
    std::vector<float>* out_acoustic_261) const
{
    if (!loaded_ || !pcm16k || n_samples == 0) return false;
    const int n_fft = cfg_.n_fft;          // 400
    const int hop = cfg_.hop_length;       // 160
    const int n_bins = n_fft / 2 + 1;      // 201
    const int n_mel = cfg_.n_mel;          // 128
    const int n_frames_win = cfg_.max_source_pos * 2; // 3000

    // Clamp to 30 seconds (480,000 samples) per Whisper window
    const size_t use_samples = std::min<size_t>(n_samples, static_cast<size_t>(cfg_.sample_rate) * 30u);
    const size_t pad_half = static_cast<size_t>(n_fft / 2); // 200

    // Ensure at least pad_half + 1 samples for reflective start padding (exact match to mtmd-audio.cpp)
    std::vector<float> src;
    const float* s_ptr = pcm16k;
    size_t s_len = use_samples;
    if (s_len < pad_half + 1) {
        src.assign(pad_half + 1, 0.0f);
        std::memcpy(src.data(), pcm16k, s_len * sizeof(float));
        s_ptr = src.data();
        s_len = src.size();
    }

    // Active frames covering real audio (trailing silence frames beyond active_frames all have identical power=0 -> -10)
    const int real_frames = std::clamp<int>(static_cast<int>((use_samples - 1u) / static_cast<size_t>(hop) + 1u), 1, n_frames_win);
    const int active_frames = std::min(n_frames_win, real_frames + 3);
    const size_t padded_len = std::max<size_t>(
        static_cast<size_t>(active_frames - 1) * static_cast<size_t>(hop) + static_cast<size_t>(n_fft),
        s_len + pad_half * 2);

    std::vector<float> padded(padded_len, 0.0f);
    std::memcpy(padded.data() + pad_half, s_ptr, s_len * sizeof(float));
    // Reflective pad 200 samples at start
    for (size_t i = 0; i < pad_half; ++i) {
        padded[pad_half - 1u - i] = s_ptr[1u + i];
    }

    // Compute log10 mel spectrogram for active_frames, track global max
    out_mel_128x3000.assign(static_cast<size_t>(n_mel) * static_cast<size_t>(n_frames_win), -10.0f);
    const bool want_ac = (out_acoustic_261 != nullptr && sb_loaded_);
    std::vector<float> mel_lin_active;
    std::vector<float> raw_log_active;
    if (want_ac) {
        mel_lin_active.assign(static_cast<size_t>(n_mel) * static_cast<size_t>(active_frames), 0.0f);
        raw_log_active.assign(static_cast<size_t>(n_mel) * static_cast<size_t>(active_frames), -10.0f);
    }
    std::vector<float> win_buf(static_cast<size_t>(n_fft));
    std::vector<float> mag2(static_cast<size_t>(n_bins));

    float mmax = -1e20f;
    for (int f = 0; f < active_frames; ++f) {
        const float* seg = padded.data() + static_cast<size_t>(f) * static_cast<size_t>(hop);
        for (int n = 0; n < n_fft; ++n) {
            win_buf[static_cast<size_t>(n)] = seg[n] * hann_[static_cast<size_t>(n)];
        }
        // Real-input DFT magnitude squared (201 bins x 400 samples, auto-vectorized NEON)
        for (int k = 0; k < n_bins; ++k) {
            const float* cs = dft_cos_.data() + static_cast<size_t>(k) * static_cast<size_t>(n_fft);
            const float* sn = dft_sin_.data() + static_cast<size_t>(k) * static_cast<size_t>(n_fft);
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < n_fft; ++n) {
                const float x = win_buf[static_cast<size_t>(n)];
                re += x * cs[n];
                im -= x * sn[n];
            }
            mag2[static_cast<size_t>(k)] = re * re + im * im;
        }
        // Mel filterbank projection + log10(max(val, 1e-10))
        for (int m = 0; m < n_mel; ++m) {
            const float* fb = mel_fb_.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
            float sum = 0.0f;
            for (int k = 0; k < n_bins; ++k) {
                sum += fb[k] * mag2[static_cast<size_t>(k)];
            }
            if (want_ac) {
                mel_lin_active[static_cast<size_t>(m) * static_cast<size_t>(active_frames) + static_cast<size_t>(f)] = sum;
            }
            if (sum < 1e-10f) sum = 1e-10f;
            const float lv = std::log10(sum);
            if (want_ac) {
                raw_log_active[static_cast<size_t>(m) * static_cast<size_t>(active_frames) + static_cast<size_t>(f)] = lv;
            }
            out_mel_128x3000[static_cast<size_t>(m) * static_cast<size_t>(n_frames_win) + static_cast<size_t>(f)] = lv;
            if (lv > mmax) mmax = lv;
        }
    }

    // Whisper dynamic-range clamp & normalization: clamp >= mmax - 8.0, then (x + 4.0) / 4.0
    const float floor_v = mmax - 8.0f;
    const float silent_norm = (std::max(-10.0f, floor_v) + 4.0f) * 0.25f;
    for (int m = 0; m < n_mel; ++m) {
        float* row = out_mel_128x3000.data() + static_cast<size_t>(m) * static_cast<size_t>(n_frames_win);
        for (int f = 0; f < active_frames; ++f) {
            float v = row[f];
            if (v < floor_v) v = floor_v;
            row[f] = (v + 4.0f) * 0.25f;
        }
        for (int f = active_frames; f < n_frames_win; ++f) {
            row[f] = silent_norm;
        }
    }

    out_real_frames = real_frames;
    const int n_enc = (real_frames + 1) / 2;
    out_n_tokens = std::max(1, (n_enc + cfg_.stack_factor - 1) / cfg_.stack_factor);

    if (want_ac) {
        out_acoustic_261->assign(static_cast<size_t>(out_n_tokens) * 261u, 0.0f);
        for (int t = 0; t < out_n_tokens; ++t) {
            float* dst = out_acoustic_261->data() + static_cast<size_t>(t) * 261u;
            int f0 = std::min(real_frames - 1, t * 16);
            int f1 = std::min(real_frames, (t + 1) * 16);
            if (f1 <= f0) f1 = f0 + 1;
            const float inv_fn = 1.0f / static_cast<float>(f1 - f0);

            double p_sum = 0.0;
            double p_num = 0.0;
            for (int m = 0; m < 128; ++m) {
                const float* rl_row = raw_log_active.data() + static_cast<size_t>(m) * static_cast<size_t>(active_frames);
                const float* ml_row = mel_lin_active.data() + static_cast<size_t>(m) * static_cast<size_t>(active_frames);
                float mu = 0.0f;
                double mp = 0.0;
                for (int f = f0; f < f1; ++f) {
                    float sc = (rl_row[f] + 4.0f) * 0.25f;
                    if (sc < -1.5f) sc = -1.5f;
                    if (sc > 2.0f) sc = 2.0f;
                    mu += sc;
                    mp += static_cast<double>(ml_row[f]);
                }
                mu *= inv_fn;
                float var = 0.0f;
                for (int f = f0; f < f1; ++f) {
                    float sc = (rl_row[f] + 4.0f) * 0.25f;
                    if (sc < -1.5f) sc = -1.5f;
                    if (sc > 2.0f) sc = 2.0f;
                    float d = sc - mu;
                    var += d * d;
                }
                float sd = std::sqrt(var * inv_fn) * 0.5f;
                if (sd > 2.0f) sd = 2.0f;
                dst[m] = mu;
                dst[128 + m] = sd;
                double m_pow = mp * static_cast<double>(inv_fn);
                p_sum += m_pow;
                p_num += m_pow * (static_cast<double>(m) / 127.0);
            }

            // Raw 160ms PCM segment (2560 samples)
            const size_t s0 = std::min(s_len - 1u, static_cast<size_t>(t) * 2560u);
            const size_t s1 = std::min(s_len, static_cast<size_t>(t + 1) * 2560u);
            const size_t sn = (s1 > s0) ? (s1 - s0) : 0u;
            double e_sq = 0.0;
            double mean_x = 0.0;
            int zc = 0;
            for (size_t i = 0; i < sn; ++i) {
                const float v = s_ptr[s0 + i];
                e_sq += static_cast<double>(v) * static_cast<double>(v);
                mean_x += static_cast<double>(v);
                if (i + 1 < sn && (v * s_ptr[s0 + i + 1]) < 0.0f) ++zc;
            }
            const double rms = (sn > 0) ? std::sqrt(e_sq / static_cast<double>(sn)) : 0.0;
            float log_rms = static_cast<float>((std::log10(rms + 1e-9) + 4.0) * 0.25);
            if (log_rms < -1.5f) log_rms = -1.5f;
            if (log_rms > 1.0f) log_rms = 1.0f;
            const float zcr = (rms > 1e-4 && sn > 1) ? static_cast<float>(zc) / static_cast<float>(sn - 1) : 0.0f;
            const float centroid = (p_sum > 1e-8) ? static_cast<float>(p_num / p_sum) : 0.0f;

            // Fast exact autocorrelation F0 estimator (66.7 Hz - 400 Hz, matches Python bit-for-bit!)
            float f0_norm = 0.0f, voiced = 0.0f;
            if (sn >= 320) {
                const float mu_x = static_cast<float>(mean_x / static_cast<double>(sn));
                std::vector<float> xv(sn);
                std::vector<double> cs(sn + 1u, 0.0);
                for (size_t i = 0; i < sn; ++i) {
                    xv[i] = s_ptr[s0 + i] - mu_x;
                    cs[i + 1u] = cs[i] + static_cast<double>(xv[i]) * static_cast<double>(xv[i]);
                }
                const double x_rms = std::sqrt(cs[sn] / static_cast<double>(sn));
                const int max_lag = std::min(240, static_cast<int>(sn) - 33);
                if (x_rms >= 0.003 && max_lag >= 40) {
                    const int n_lags = max_lag - 40 + 1;
                    std::vector<float> r_arr(static_cast<size_t>(n_lags), 0.0f);
                    float gmax = -1.0f;
                    int best_i = 0;
                    for (int li = 0; li < n_lags; ++li) {
                        const int lag = 40 + li;
                        const size_t mlen = sn - static_cast<size_t>(lag);
                        double dot = 0.0;
                        const float* a = xv.data();
                        const float* b = xv.data() + lag;
                        for (size_t i = 0; i < mlen; ++i) dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                        const double ea = cs[mlen];
                        const double eb = cs[sn] - cs[static_cast<size_t>(lag)];
                        const double den = std::sqrt(std::max(1e-12, ea * eb));
                        const float rv = static_cast<float>(dot / den);
                        r_arr[static_cast<size_t>(li)] = rv;
                        if (rv > gmax) { gmax = rv; best_i = li; }
                    }
                    if (gmax >= 0.45f) {
                        const float thresh = std::max(0.45f, 0.88f * gmax);
                        for (int idx = 1; idx < best_i; ++idx) {
                            if (r_arr[static_cast<size_t>(idx)] >= thresh &&
                                r_arr[static_cast<size_t>(idx)] >= r_arr[static_cast<size_t>(idx - 1)] &&
                                r_arr[static_cast<size_t>(idx)] >= r_arr[static_cast<size_t>(idx + 1)]) {
                                best_i = idx;
                                break;
                            }
                        }
                        const int best_lag = 40 + best_i;
                        const float f0_hz = 16000.0f / static_cast<float>(best_lag);
                        f0_norm = std::min(1.0f, f0_hz / 400.0f);
                        voiced = std::min(1.0f, std::max(0.0f, r_arr[static_cast<size_t>(best_i)]));
                    }
                }
            }

            dst[256] = log_rms;
            dst[257] = zcr;
            dst[258] = centroid;
            dst[259] = f0_norm;
            dst[260] = voiced;
        }
    }
    return true;
}

bool AudioEncoder::try_load_sidebranch(const std::string& gguf_path) {
    sb_loaded_ = false;
    // Search sidecar paths next to the audio GGUF
    std::string dir = ".";
    size_t slash = gguf_path.find_last_of("/\\");
    if (slash != std::string::npos) dir = gguf_path.substr(0, slash);
    std::vector<std::string> cands = {
        gguf_path + ".sidebranch.safetensors",
        dir + "/acoustic_sidebranch_v4.safetensors",
        dir + "/acoustic_sidebranch.safetensors",
    };
    std::string sb_path;
    for (const auto& c : cands) {
        std::ifstream ifs(c, std::ios::binary);
        if (ifs.good()) { sb_path = c; break; }
    }
    if (sb_path.empty()) return false;

    std::ifstream ifs(sb_path, std::ios::binary);
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (16u << 20)) return false;
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return false;
    const uint64_t base = 8u + hdr_len;

    auto read_f32_tensor = [&](const std::string& key, size_t want_elems, std::vector<float>& dst) -> bool {
        const std::string needle = "\"" + key + "\"";
        size_t p = hdr.find(needle);
        if (p == std::string::npos) return false;
        size_t o = hdr.find("\"data_offsets\"", p);
        if (o == std::string::npos) return false;
        size_t lb = hdr.find('[', o);
        size_t cm = hdr.find(',', lb);
        size_t rb = hdr.find(']', cm);
        if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos) return false;
        uint64_t s_off = std::stoull(hdr.substr(lb + 1, cm - lb - 1));
        uint64_t e_off = std::stoull(hdr.substr(cm + 1, rb - cm - 1));
        if (e_off < s_off || (e_off - s_off) != want_elems * sizeof(float)) return false;
        dst.resize(want_elems);
        ifs.seekg(static_cast<std::streamoff>(base + s_off), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(want_elems * sizeof(float)));
        return static_cast<bool>(ifs);
    };

    if (!read_f32_tensor("norm.weight",  261u, sb_norm_w_) ||
        !read_f32_tensor("norm.bias",    261u, sb_norm_b_) ||
        !read_f32_tensor("conv1.weight", 512u * 261u * 3u, sb_conv1_w_) ||
        !read_f32_tensor("conv1.bias",   512u, sb_conv1_b_) ||
        !read_f32_tensor("norm2.weight", 512u, sb_norm2_w_) ||
        !read_f32_tensor("norm2.bias",   512u, sb_norm2_b_) ||
        !read_f32_tensor("fc2.weight",   2048u * 512u, sb_fc2_w_) ||
        !read_f32_tensor("fc2.bias",     2048u, sb_fc2_b_)) {
        std::fprintf(stderr, "[obsidian-audio] WARN: sidebranch %s missing/mismatched tensors\n", sb_path.c_str());
        return false;
    }
    sb_loaded_ = true;
    std::printf("[obsidian-audio] Residual Acoustic Side-Branch active (%s, 261->512(k=3)->2048)\n", sb_path.c_str());
    std::fflush(stdout);
    return true;
}

void AudioEncoder::apply_sidebranch(
    const std::vector<float>& acoustic_261,
    int n_tokens,
    std::vector<float>& inout_embeddings) const
{
    if (!sb_loaded_ || n_tokens <= 0) return;
    if (acoustic_261.size() < static_cast<size_t>(n_tokens) * 261u) return;
    if (inout_embeddings.size() < static_cast<size_t>(n_tokens) * 2048u) return;
    static const float sb_scale = []() {
        const char* e = std::getenv("OBSIDIAN_AUDIO_SB_SCALE");
        return e ? std::strtof(e, nullptr) : 0.68f;
    }();
    if (sb_scale == 0.0f) return;

    // 1. LayerNorm(261, eps=1e-5)
    std::vector<float> x1(static_cast<size_t>(n_tokens) * 261u);
    for (int t = 0; t < n_tokens; ++t) {
        const float* src = acoustic_261.data() + static_cast<size_t>(t) * 261u;
        float* dst = x1.data() + static_cast<size_t>(t) * 261u;
        float mu = 0.0f;
        for (int i = 0; i < 261; ++i) mu += src[i];
        mu /= 261.0f;
        float var = 0.0f;
        for (int i = 0; i < 261; ++i) { float d = src[i] - mu; var += d * d; }
        const float inv = 1.0f / std::sqrt(var / 261.0f + 1e-5f);
        for (int i = 0; i < 261; ++i) dst[i] = (src[i] - mu) * inv * sb_norm_w_[static_cast<size_t>(i)] + sb_norm_b_[static_cast<size_t>(i)];
    }

    // 2. Conv1d(261 -> 512, k=3, pad=1) + SiLU + LayerNorm(512, eps=1e-5)
    std::vector<float> h(static_cast<size_t>(n_tokens) * 512u, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        float* h_t = h.data() + static_cast<size_t>(t) * 512u;
        const float* xm1 = (t > 0) ? (x1.data() + static_cast<size_t>(t - 1) * 261u) : nullptr;
        const float* x0  = x1.data() + static_cast<size_t>(t) * 261u;
        const float* xp1 = (t + 1 < n_tokens) ? (x1.data() + static_cast<size_t>(t + 1) * 261u) : nullptr;
        for (int oc = 0; oc < 512; ++oc) {
            const float* w = sb_conv1_w_.data() + static_cast<size_t>(oc) * (261u * 3u);
            float acc = sb_conv1_b_[static_cast<size_t>(oc)];
            for (int ic = 0; ic < 261; ++ic) {
                const float* w_ic = w + static_cast<size_t>(ic) * 3u;
                if (xm1) acc += xm1[ic] * w_ic[0];
                acc += x0[ic] * w_ic[1];
                if (xp1) acc += xp1[ic] * w_ic[2];
            }
            // SiLU
            h_t[oc] = acc / (1.0f + std::exp(-acc));
        }
        // LayerNorm(512, eps=1e-5)
        float mu = 0.0f;
        for (int i = 0; i < 512; ++i) mu += h_t[i];
        mu /= 512.0f;
        float var = 0.0f;
        for (int i = 0; i < 512; ++i) { float d = h_t[i] - mu; var += d * d; }
        const float inv = 1.0f / std::sqrt(var / 512.0f + 1e-5f);
        for (int i = 0; i < 512; ++i) h_t[i] = (h_t[i] - mu) * inv * sb_norm2_w_[static_cast<size_t>(i)] + sb_norm2_b_[static_cast<size_t>(i)];

        // 3. Linear(512 -> 2048) added directly to Ultravox embedding!
        float* emb_t = inout_embeddings.data() + static_cast<size_t>(t) * 2048u;
        for (int od = 0; od < 2048; ++od) {
            const float* w = sb_fc2_w_.data() + static_cast<size_t>(od) * 512u;
            float acc = sb_fc2_b_[static_cast<size_t>(od)];
            for (int i = 0; i < 512; ++i) acc += h_t[i] * w[i];
            emb_t[od] += acc * sb_scale;
        }
    }
}

bool decode_audio_memory(
    const uint8_t* data,
    size_t size,
    const std::string& fmt_hint,
    std::vector<float>& out_pcm16k,
    std::string& err)
{
    out_pcm16k.clear();
    if (!data || size == 0) { err = "empty audio payload"; return false; }

    // 1. Raw PCM16 (16 kHz mono signed 16-bit LE)
    if ((fmt_hint == "pcm" || fmt_hint == "pcm16" || fmt_hint == "raw") &&
        !(size >= 12 && std::memcmp(data, "RIFF", 4) == 0)) {
        const size_t ns = size / 2u;
        out_pcm16k.resize(ns);
        const auto* s16 = reinterpret_cast<const int16_t*>(data);
        for (size_t i = 0; i < ns; ++i) out_pcm16k[i] = static_cast<float>(s16[i]) * (1.0f / 32768.0f);
        return !out_pcm16k.empty();
    }

    // 2. Fast zero-subprocess RIFF/WAVE parser (PCM16, PCM24, PCM32, IEEE float32, any sample rate & channel count)
    if (size >= 44 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WAVE", 4) == 0) {
        uint16_t audio_fmt = 0, channels = 0, bps = 0;
        uint32_t sample_rate = 0;
        const uint8_t* pcm_ptr = nullptr;
        uint32_t pcm_bytes = 0;
        size_t pos = 12;
        while (pos + 8 <= size) {
            const uint8_t* cid = data + pos;
            const uint32_t csz = rd32(data + pos + 4);
            pos += 8;
            if (pos + csz > size && std::memcmp(cid, "data", 4) != 0) break;
            if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
                audio_fmt = rd16(data + pos + 0);
                channels = rd16(data + pos + 2);
                sample_rate = rd32(data + pos + 4);
                bps = rd16(data + pos + 14);
                if (audio_fmt == 0xFFFE && csz >= 40) audio_fmt = rd16(data + pos + 24);
            } else if (std::memcmp(cid, "data", 4) == 0) {
                pcm_ptr = data + pos;
                pcm_bytes = static_cast<uint32_t>(std::min<size_t>(csz, size - pos));
                break;
            }
            pos += csz + (csz & 1u);
        }
        if (pcm_ptr && pcm_bytes > 0 && channels >= 1 && sample_rate >= 4000 && sample_rate <= 192000) {
            const int bytes_per_sample = bps / 8;
            if (bytes_per_sample >= 2 && bytes_per_sample <= 4 && (audio_fmt == 1 || audio_fmt == 3)) {
                const size_t stride = static_cast<size_t>(bytes_per_sample) * static_cast<size_t>(channels);
                const size_t n_frames = pcm_bytes / stride;
                std::vector<float> mono(n_frames);
                const float inv_ch = 1.0f / static_cast<float>(channels);
                for (size_t i = 0; i < n_frames; ++i) {
                    float acc = 0.0f;
                    for (uint16_t ch = 0; ch < channels; ++ch) {
                        const uint8_t* sp = pcm_ptr + i * stride + static_cast<size_t>(ch) * static_cast<size_t>(bytes_per_sample);
                        if (audio_fmt == 3 && bps == 32) {
                            float v; std::memcpy(&v, sp, 4); acc += v;
                        } else if (audio_fmt == 1 && bps == 16) {
                            int16_t v; std::memcpy(&v, sp, 2); acc += static_cast<float>(v) * (1.0f / 32768.0f);
                        } else if (audio_fmt == 1 && bps == 24) {
                            int32_t v = int32_t(sp[0]) | (int32_t(sp[1]) << 8) | (int32_t(static_cast<int8_t>(sp[2])) << 16);
                            acc += static_cast<float>(v) * (1.0f / 8388608.0f);
                        } else if (audio_fmt == 1 && bps == 32) {
                            int32_t v; std::memcpy(&v, sp, 4); acc += static_cast<float>(v) * (1.0f / 2147483648.0f);
                        }
                    }
                    mono[i] = acc * inv_ch;
                }
                resample_linear_to_16k(mono, static_cast<int>(sample_rate), out_pcm16k);
                return !out_pcm16k.empty();
            }
        }
    }

    // 3. Fallback via ffmpeg for compressed audio (mp3, m4a, ogg, webm, flac, aiff, etc.)
#ifndef _WIN32
    char tmp_in[] = "/tmp/obs_aud_XXXXXX";
    int tfd = ::mkstemp(tmp_in);
    if (tfd < 0) { err = "audio: mkstemp failed"; return false; }
    size_t wr = 0;
    while (wr < size) {
        ssize_t n = ::write(tfd, data + wr, size - wr);
        if (n <= 0) break;
        wr += static_cast<size_t>(n);
    }
    ::close(tfd);
    std::string cmd = "ffmpeg -y -loglevel error -i '" + std::string(tmp_in) + "' -f f32le -ac 1 -ar 16000 pipe:1";
    FILE* fp = ::popen(cmd.c_str(), "r");
    if (!fp) { ::unlink(tmp_in); err = "audio: ffmpeg popen failed"; return false; }
    std::vector<uint8_t> raw_f32;
    uint8_t buf[8192];
    for (;;) {
        size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n == 0) break;
        raw_f32.insert(raw_f32.end(), buf, buf + n);
        if (raw_f32.size() > 16u * 1024u * 1024u) break;
    }
    ::pclose(fp);
    ::unlink(tmp_in);
    const size_t nf = raw_f32.size() / sizeof(float);
    if (nf == 0) { err = "audio: ffmpeg produced 0 samples"; return false; }
    out_pcm16k.resize(nf);
    std::memcpy(out_pcm16k.data(), raw_f32.data(), nf * sizeof(float));
    return true;
#else
    err = "audio: unsupported format (expected RIFF WAV)";
    return false;
#endif
}

} // namespace obsidian
