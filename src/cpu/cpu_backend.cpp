#include "obsidian/backend.hpp"
#include "obsidian/quant.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

namespace obsidian {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Lightweight parallel-for thread pool (zero external deps, works on Windows & macOS)
class ThreadPool {
public:
    explicit ThreadPool(int n_threads) {
        if (n_threads <= 0) {
            n_threads = static_cast<int>(std::thread::hardware_concurrency());
            if (n_threads <= 0) n_threads = 4;
            if (n_threads > 16) n_threads = 16;
        }
        n_threads_ = n_threads;
        workers_.reserve(static_cast<size_t>(n_threads_ - 1));
        for (int i = 1; i < n_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }

    int num_threads() const { return n_threads_; }

    void parallel_for(int count, const std::function<void(int, int)>& fn) {
        if (count <= 0) return;
        if (n_threads_ <= 1 || count == 1) {
            fn(0, count);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &fn;
            count_ = count;
            active_ = n_threads_ - 1;
            ++gen_;
        }
        cv_.notify_all();

        // Thread 0 slice
        const int c0 = 0;
        const int c1 = count / n_threads_;
        if (c1 > c0) fn(c0, c1);

        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this]() { return active_ == 0; });
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            const std::function<void(int, int)>* fn = nullptr;
            int total = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, my_gen]() { return gen_ != my_gen; });
                my_gen = gen_;
                if (stop_) return;
                fn = task_;
                total = count_;
            }
            const int lo = (total * tid) / n_threads_;
            const int hi = (total * (tid + 1)) / n_threads_;
            if (hi > lo) (*fn)(lo, hi);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--active_ == 0) done_cv_.notify_one();
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    const std::function<void(int, int)>* task_ = nullptr;
    int count_ = 0;
    int active_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

inline float sigmoidf(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf(float x) noexcept    { return x / (1.0f + std::exp(-x)); }

// Weighted RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps) * gamma[i]
void rms_norm_weighted(const float* x, const float* gamma, float* out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        const float p = x[i] * x[i];
        ss += static_cast<double>(p);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (int i = 0; i < n; ++i) out[i] = scale * x[i] * gamma[i];
}

// NeoX half-split RoPE over first n_rot=64 dims of a head_dim vector
void rope_apply_inplace(float* x, int rows, int head_dim, int n_rot, float theta_base, int pos) {
    const int half = n_rot / 2;
    const float theta_scale = std::pow(theta_base, -2.0f / static_cast<float>(n_rot));
    float c[32], s[32];
    for (int pair = 0; pair < half; ++pair) {
        const float ang = static_cast<float>(pos) * std::pow(theta_scale, static_cast<float>(pair));
        c[pair] = std::cos(ang);
        s[pair] = std::sin(ang);
    }
    for (int r = 0; r < rows; ++r) {
        float* row = x + static_cast<size_t>(r) * head_dim;
        for (int pair = 0; pair < half; ++pair) {
            const float a = row[pair];
            const float b = row[pair + half];
            row[pair]        = a * c[pair] - b * s[pair];
            row[pair + half] = a * s[pair] + b * c[pair];
        }
    }
}

// GEMV: INT8 row-major [n_out, n_in] + FP32 per-row scale
void gemv_i8(ThreadPool& pool, const I8MatrixView& w, const float* x, float* y) {
    const int n_in = w.n_in;
    const int n_out = w.n_out;
    pool.parallel_for(n_out, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int8_t* row = w.codes + static_cast<size_t>(r) * n_in;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int j = 0;
            for (; j + 3 < n_in; j += 4) {
                acc0 += static_cast<float>(row[j + 0]) * x[j + 0];
                acc1 += static_cast<float>(row[j + 1]) * x[j + 1];
                acc2 += static_cast<float>(row[j + 2]) * x[j + 2];
                acc3 += static_cast<float>(row[j + 3]) * x[j + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; j < n_in; ++j) acc += static_cast<float>(row[j]) * x[j];
            y[r] = acc * w.scales[r];
        }
    });
}

// GEMV: FP8 E4M3FN [rows, cols] + BF16 per-row scale
void gemv_fp8(ThreadPool& pool, const Fp8MatrixView& w, const float* x, float* y) {
    const int rows = w.rows;
    const int cols = w.cols;
    pool.parallel_for(rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = w.codes + static_cast<size_t>(r) * cols;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int j = 0;
            for (; j + 3 < cols; j += 4) {
                acc0 += kE4M3FnLut.v[row[j + 0]] * x[j + 0];
                acc1 += kE4M3FnLut.v[row[j + 1]] * x[j + 1];
                acc2 += kE4M3FnLut.v[row[j + 2]] * x[j + 2];
                acc3 += kE4M3FnLut.v[row[j + 3]] * x[j + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; j < cols; ++j) acc += kE4M3FnLut.v[row[j]] * x[j];
            y[r] = acc * bf16_to_f32(w.scales[r]);
        }
    });
}

// GEMV: BF16 [n_out, n_in]
void gemv_bf16(ThreadPool& pool, const uint16_t* w, const float* x, float* y, int n_in, int n_out) {
    pool.parallel_for(n_out, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* row = w + static_cast<size_t>(r) * n_in;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int j = 0;
            for (; j + 3 < n_in; j += 4) {
                acc0 += bf16_to_f32(row[j + 0]) * x[j + 0];
                acc1 += bf16_to_f32(row[j + 1]) * x[j + 1];
                acc2 += bf16_to_f32(row[j + 2]) * x[j + 2];
                acc3 += bf16_to_f32(row[j + 3]) * x[j + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; j < n_in; ++j) acc += bf16_to_f32(row[j]) * x[j];
            y[r] = acc;
        }
    });
}

// Single NVFP4 row dot product against FP32 x[n_in] (exact match to Basalt/ggml NVFP4 contract!)
inline float nvfp4_row_dot(const uint8_t* row_bytes, const float* x, int n_in) noexcept {
    const int nb = n_in / QK_NVFP4;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const BlockNvfp4*>(row_bytes + static_cast<size_t>(b) * sizeof(BlockNvfp4));
        const float* xb = x + b * QK_NVFP4;
        for (int s = 0; s < 4; ++s) {
            const float d = kUe4M3HalfLut.v[blk->d[s] & 0x7Fu];
            const uint8_t* qs = blk->qs + s * 8;
            const float* xs = xb + s * 16;
            float sub_sum = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = qs[j];
                sub_sum += static_cast<float>(kValuesFp4[byte & 0x0Fu]) * xs[j];
                sub_sum += static_cast<float>(kValuesFp4[byte >> 4])    * xs[j + 8];
            }
            total += sub_sum * d;
        }
    }
    return total;
}

// ============================================================================
// CPU Session State (GDN states, QSA KV cache + indexer, PLE conv history)
// ============================================================================
struct QsaCpuState {
    KvFormat kv_fmt = KvFormat::NVFP4;
    int max_ctx = 0;
    int capacity = 0;
    int n_kv_heads = 2;
    int head_dim = 256;
    int idx_dim = 128;
    int idx_block = 4;

    // KV storage (elastic growth in 8192-token chunks)
    std::vector<uint16_t> k_fp16, v_fp16; // [cap * n_kv_heads * head_dim]
    std::vector<int8_t>   k_i8, v_i8;     // [cap * n_kv_heads * head_dim]
    std::vector<uint16_t> k_i8s, v_i8s;   // [cap * n_kv_heads * (head_dim / 16)] fp16 scales per 16
    std::vector<uint8_t>  k_fp4, v_fp4;   // [cap * n_kv_heads * 144] FWHT-256 rotated NVFP4

    // QSA Block-4 Indexer state
    std::vector<float> idx_tail;   // [3 * idx_dim]
    std::vector<float> idx_dead;   // [idx_dim]
    std::vector<float> idx_pooled; // [(cap / 4 + 2) * idx_dim]

    void init(int max_c, int init_c, KvFormat fmt, int n_kv, int hd, int idim) {
        max_ctx = max_c;
        kv_fmt = fmt;
        n_kv_heads = n_kv;
        head_dim = hd;
        idx_dim = idim;
        capacity = 0;
        idx_tail.assign(static_cast<size_t>(3 * idx_dim), 0.0f);
        idx_dead.assign(static_cast<size_t>(idx_dim), 0.0f);
        ensure_capacity(std::min(max_c, std::max(init_c, 1024)));
    }

    void ensure_capacity(int need_cells) {
        if (need_cells <= capacity) return;
        int new_cap = std::max(capacity, 4096);
        while (new_cap < need_cells) new_cap = std::min(max_ctx, new_cap * 2);
        const size_t rows = static_cast<size_t>(new_cap) * static_cast<size_t>(n_kv_heads);
        if (kv_fmt == KvFormat::FP16) {
            k_fp16.resize(rows * head_dim, 0);
            v_fp16.resize(rows * head_dim, 0);
        } else if (kv_fmt == KvFormat::INT8) {
            k_i8.resize(rows * head_dim, 0);
            v_i8.resize(rows * head_dim, 0);
            k_i8s.resize(rows * (head_dim / 16), 0);
            v_i8s.resize(rows * (head_dim / 16), 0);
        } else {
            k_fp4.resize(rows * 144, 0);
            v_fp4.resize(rows * 144, 0);
        }
        idx_pooled.resize(static_cast<size_t>(new_cap / idx_block + 2) * idx_dim, 0.0f);
        capacity = new_cap;
    }

    void reset() {
        std::fill(idx_tail.begin(), idx_tail.end(), 0.0f);
        std::fill(idx_dead.begin(), idx_dead.end(), 0.0f);
        std::fill(idx_pooled.begin(), idx_pooled.end(), 0.0f);
    }

    uint64_t bytes_used() const {
        return k_fp16.size() * 2 + v_fp16.size() * 2
             + k_i8.size() + v_i8.size() + k_i8s.size() * 2 + v_i8s.size() * 2
             + k_fp4.size() + v_fp4.size()
             + idx_pooled.size() * 4;
    }

    void append_kv(int pos, const float* k_in, const float* v_in) {
        ensure_capacity(pos + 1);
        for (int h = 0; h < n_kv_heads; ++h) {
            const size_t row = static_cast<size_t>(pos) * n_kv_heads + h;
            const float* kh = k_in + h * head_dim;
            const float* vh = v_in + h * head_dim;
            if (kv_fmt == KvFormat::FP16) {
                uint16_t* kd = k_fp16.data() + row * head_dim;
                uint16_t* vd = v_fp16.data() + row * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    kd[d] = f32_to_f16(kh[d]);
                    vd[d] = f32_to_f16(vh[d]);
                }
            } else if (kv_fmt == KvFormat::INT8) {
                auto quant_row = [&](const float* src, int8_t* dst, uint16_t* sc) {
                    for (int g = 0; g < head_dim / 16; ++g) {
                        float amax = 0.0f;
                        for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(src[g * 16 + j]));
                        const float s = amax / 127.0f;
                        const float inv = s > 0.0f ? (1.0f / s) : 0.0f;
                        sc[g] = f32_to_f16(s);
                        for (int j = 0; j < 16; ++j) {
                            int q = static_cast<int>(std::nearbyint(src[g * 16 + j] * inv));
                            dst[g * 16 + j] = static_cast<int8_t>(std::clamp(q, -127, 127));
                        }
                    }
                };
                quant_row(kh, k_i8.data() + row * head_dim, k_i8s.data() + row * (head_dim / 16));
                quant_row(vh, v_i8.data() + row * head_dim, v_i8s.data() + row * (head_dim / 16));
            } else {
                float ktmp[256], vtmp[256];
                std::memcpy(ktmp, kh, 256 * sizeof(float));
                std::memcpy(vtmp, vh, 256 * sizeof(float));
                fwht256_inplace(ktmp);
                fwht256_inplace(vtmp);
                quantize_nvfp4_256(ktmp, k_fp4.data() + row * 144);
                quantize_nvfp4_256(vtmp, v_fp4.data() + row * 144);
            }
        }
    }

    void load_kv_row(int pos, int kv_h, float* k_out, float* v_out) const {
        const size_t row = static_cast<size_t>(pos) * n_kv_heads + kv_h;
        if (kv_fmt == KvFormat::FP16) {
            const uint16_t* ks = k_fp16.data() + row * head_dim;
            const uint16_t* vs = v_fp16.data() + row * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                k_out[d] = f16_to_f32(ks[d]);
                v_out[d] = f16_to_f32(vs[d]);
            }
        } else if (kv_fmt == KvFormat::INT8) {
            const int8_t* kq = k_i8.data() + row * head_dim;
            const int8_t* vq = v_i8.data() + row * head_dim;
            const uint16_t* ks = k_i8s.data() + row * (head_dim / 16);
            const uint16_t* vs = v_i8s.data() + row * (head_dim / 16);
            for (int g = 0; g < head_dim / 16; ++g) {
                const float sk = f16_to_f32(ks[g]);
                const float sv = f16_to_f32(vs[g]);
                for (int j = 0; j < 16; ++j) {
                    k_out[g * 16 + j] = static_cast<float>(kq[g * 16 + j]) * sk;
                    v_out[g * 16 + j] = static_cast<float>(vq[g * 16 + j]) * sv;
                }
            }
        } else {
            dequant_nvfp4_256(k_fp4.data() + row * 144, k_out);
            dequant_nvfp4_256(v_fp4.data() + row * 144, v_out);
        }
    }
};

struct CpuSession : public SessionHandle {
    ModelConfig cfg;
    KvFormat kv_fmt = KvFormat::NVFP4;
    int cur_pos = 0;

    // 30 GDN layers: state [30][128 * 32 * 128] + conv_hist [30][8192 * 3]
    std::vector<std::vector<float>> gdn_state;
    std::vector<std::vector<float>> gdn_conv;

    // 10 QSA layers
    std::vector<QsaCpuState> qsa;

    // PLE Layer-1 history: [8192 * 9] + prev token window [2]
    std::vector<float> ple_hist;
    int32_t ple_prev[2] = {-1, -1};

    // Scratch buffers (reused across every step, zero mallocs during decode!)
    std::vector<float> R;          // [4 * 2048]
    std::vector<float> xn;         // [4 * 2048]
    std::vector<float> hc_lo;      // [256]
    std::vector<float> hc_gate;    // [4 * 2048]
    std::vector<float> mixed;      // [2048]
    std::vector<float> block_out;  // [2048]
    std::vector<float> inject;     // [4]

    // PLE scratch
    std::vector<float> ple_emb;    // [2048]
    std::vector<float> ple_key;    // [8192]
    std::vector<float> ple_val;    // [2048]
    std::vector<float> ple_qn;     // [8192]
    std::vector<float> ple_gated;  // [8192]
    std::vector<float> ple_norm;   // [8192]

    // GDN scratch
    std::vector<float> qkv;        // [8192]
    std::vector<float> h_gdn;      // [8192]
    std::vector<float> z_gdn;      // [4096]
    std::vector<float> y_gdn;      // [4096]
    std::vector<float> alpha_buf;  // [32]
    std::vector<float> beta_buf;   // [32]
    std::vector<float> gate_buf;   // [32]

    // QSA scratch
    std::vector<float> q_full;     // [16 * 512]
    std::vector<float> q_cur;      // [16 * 256]
    std::vector<float> k_cur;      // [2 * 256]
    std::vector<float> v_cur;      // [2 * 256]
    std::vector<float> idx_raw;    // [128]
    std::vector<float> idx_q;      // [4 * 128]
    std::vector<float> attn_out;   // [16 * 256]

    // MoE scratch
    std::vector<float> router_logits; // [256]
    std::vector<float> shexp_gate;    // [512]
    std::vector<float> shexp_up;      // [512]
    std::vector<float> shexp_out;     // [2048]
    std::vector<float> exp_parts;     // [8 * 2048]

    void init(const ModelConfig& c, int max_ctx, KvFormat fmt) {
        cfg = c;
        kv_fmt = fmt;
        const int n_gdn = cfg.n_gdn_layers();
        const int n_qsa = cfg.n_qsa_layers();
        gdn_state.resize(n_gdn);
        gdn_conv.resize(n_gdn);
        for (int i = 0; i < n_gdn; ++i) {
            gdn_state[i].assign(static_cast<size_t>(cfg.ssm_state_size) * cfg.ssm_v_heads * cfg.ssm_state_size, 0.0f);
            gdn_conv[i].assign(static_cast<size_t>(cfg.ssm_conv_ch) * (cfg.ssm_conv_kernel - 1), 0.0f);
        }
        qsa.resize(n_qsa);
        for (int i = 0; i < n_qsa; ++i) {
            qsa[i].init(max_ctx, std::min(max_ctx, 8192), fmt, cfg.n_kv_heads, cfg.head_dim, cfg.idx_dim);
        }
        const int hc_dim = cfg.hc * cfg.n_embd;
        ple_hist.assign(static_cast<size_t>(hc_dim) * PleConsts::kHistory, 0.0f);

        R.resize(hc_dim);
        xn.resize(hc_dim);
        hc_lo.resize(cfg.hc_lr);
        hc_gate.resize(hc_dim);
        mixed.resize(cfg.n_embd);
        block_out.resize(cfg.n_embd);
        inject.resize(cfg.hc);

        ple_emb.resize(cfg.n_embd);
        ple_key.resize(hc_dim);
        ple_val.resize(cfg.n_embd);
        ple_qn.resize(hc_dim);
        ple_gated.resize(hc_dim);
        ple_norm.resize(hc_dim);

        qkv.resize(cfg.ssm_conv_ch);
        h_gdn.resize(cfg.ssm_conv_ch);
        z_gdn.resize(cfg.ssm_value_dim);
        y_gdn.resize(cfg.ssm_value_dim);
        alpha_buf.resize(cfg.ssm_v_heads);
        beta_buf.resize(cfg.ssm_v_heads);
        gate_buf.resize(cfg.ssm_v_heads);

        q_full.resize(cfg.n_heads * 2 * cfg.head_dim);
        q_cur.resize(cfg.n_heads * cfg.head_dim);
        k_cur.resize(cfg.n_kv_heads * cfg.head_dim);
        v_cur.resize(cfg.n_kv_heads * cfg.head_dim);
        idx_raw.resize(cfg.idx_dim);
        idx_q.resize(cfg.idx_heads * cfg.idx_dim);
        attn_out.resize(cfg.n_heads * cfg.head_dim);

        router_logits.resize(cfg.n_experts);
        shexp_gate.resize(cfg.shared_ff);
        shexp_up.resize(cfg.shared_ff);
        shexp_out.resize(cfg.n_embd);
        exp_parts.resize(static_cast<size_t>(cfg.n_experts_used) * cfg.n_embd);
        reset();
    }

    void reset() override {
        cur_pos = 0;
        for (auto& s : gdn_state) std::fill(s.begin(), s.end(), 0.0f);
        for (auto& c : gdn_conv)  std::fill(c.begin(), c.end(), 0.0f);
        for (auto& q : qsa)       q.reset();
        std::fill(ple_hist.begin(), ple_hist.end(), 0.0f);
        ple_prev[0] = -1;
        ple_prev[1] = -1;
    }

    int current_pos() const override { return cur_pos; }
    int kv_capacity() const override { return qsa.empty() ? 0 : qsa[0].capacity; }
    uint64_t kv_bytes_used() const override {
        uint64_t total = 0;
        for (const auto& q : qsa) total += q.bytes_used();
        return total;
    }
};

class CpuBackend : public ComputeBackend {
public:
    explicit CpuBackend(int n_threads) : pool_(n_threads) {}

    std::string name() const override {
        return "CPU-Reference (" + std::to_string(pool_.num_threads()) + " threads)";
    }

    bool init(Qwen4Model& model, std::string& err) override {
        model_ = &model;
        return true;
    }

    std::unique_ptr<SessionHandle> create_session(int max_ctx, KvFormat kv_fmt, std::string& err) override {
        auto s = std::make_unique<CpuSession>();
        s->init(model_->config(), max_ctx, kv_fmt);
        return s;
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
        auto& s = static_cast<CpuSession&>(handle);
        const auto& cfg = model_->config();
        const int H = cfg.n_embd;
        const int HC = cfg.hc;
        const int HCD = HC * H;
        const float eps = cfg.rms_eps;
        const auto t_all = Clock::now();
        StepStats local_st{};

        // 1. Token embedding (Q8_0) -> broadcast across all 4 Hyper-Connection streams R[0..3]
        {
            const auto t0 = Clock::now();
            if (token_id < 0 || token_id >= cfg.vocab_size) {
                err = "token_id out of range";
                return false;
            }
            const size_t row_bytes = static_cast<size_t>(H / QK_Q8_0) * sizeof(BlockQ8_0);
            const uint8_t* row_ptr = model_->token_embd_ptr() + static_cast<size_t>(token_id) * row_bytes;
            dequant_q8_0_row(row_ptr, s.R.data(), H);
            for (int c = 1; c < HC; ++c) {
                std::memcpy(s.R.data() + c * H, s.R.data(), static_cast<size_t>(H) * sizeof(float));
            }
            local_st.embed_ms += ms_since(t0);
        }

        // Helper: Hyper-Connection gr_read
        auto gr_read = [&](const DenseTensorView& w_norm, const Fp8MatrixView& w_down,
                           const Fp8MatrixView& w_up, const DenseTensorView* w_inject) {
            const auto t0 = Clock::now();
            const float* gn = static_cast<const float*>(w_norm.data);
            for (int c = 0; c < HC; ++c) {
                rms_norm_weighted(s.R.data() + c * H, gn + c * H, s.xn.data() + c * H, H, eps);
            }
            gemv_fp8(pool_, w_down, s.xn.data(), s.hc_lo.data());
            const float inv_hc = 1.0f / static_cast<float>(HC);
            for (int i = 0; i < cfg.hc_lr; ++i) {
                s.hc_lo[i] = siluf(s.hc_lo[i] * inv_hc);
            }
            gemv_fp8(pool_, w_up, s.hc_lo.data(), s.hc_gate.data());
            for (int d = 0; d < H; ++d) {
                float sum = 0.0f;
                for (int c = 0; c < HC; ++c) {
                    const size_t idx = static_cast<size_t>(c) * H + d;
                    sum += s.xn[idx] * sigmoidf(s.hc_gate[idx]);
                }
                s.mixed[d] = sum * inv_hc;
            }
            if (w_inject != nullptr) {
                gemv_bf16(pool_, static_cast<const uint16_t*>(w_inject->data), s.xn.data(), s.inject.data(), HCD, HC);
            }
            local_st.hc_ms += ms_since(t0);
        };

        auto gr_write = [&]() {
            const auto t0 = Clock::now();
            const float inv_hc = 1.0f / static_cast<float>(HC);
            for (int c = 0; c < HC; ++c) {
                const float w = 2.0f * sigmoidf(s.inject[c] * inv_hc);
                float* rc = s.R.data() + c * H;
                for (int d = 0; d < H; ++d) rc[d] += s.block_out[d] * w;
            }
            local_st.hc_ms += ms_since(t0);
        };

        // 2. Main 40-layer loop
        for (int l = 0; l < cfg.n_layers; ++l) {
            // Layer 1 PLE injection (BEFORE layer 1 gr_read, exact match to basalt block_layer_pre!)
            if (l == cfg.ple_layer) {
                const auto t0 = Clock::now();
                model_->ple_reader().gather_token(token_id, s.ple_prev, s.ple_emb.data());
                const auto& pw = model_->ple_weights();
                gemv_bf16(pool_, static_cast<const uint16_t*>(pw.key.data),   s.ple_emb.data(), s.ple_key.data(), H, HCD);
                gemv_bf16(pool_, static_cast<const uint16_t*>(pw.value.data), s.ple_emb.data(), s.ple_val.data(), H, H);

                const float* nk_w = static_cast<const float*>(pw.norm_key.data);
                const float* nq_w = static_cast<const float*>(pw.norm_query.data);
                const float* nc_w = static_cast<const float*>(pw.norm_conv.data);
                const uint16_t* conv_w = static_cast<const uint16_t*>(pw.conv1d_f16.data);
                const float gate_scale = 1.0f / std::sqrt(static_cast<float>(H));

                float gate[4] = {};
                for (int h = 0; h < HC; ++h) {
                    rms_norm_weighted(s.ple_key.data() + h * H, nk_w + h * H, s.ple_key.data() + h * H, H, eps);
                    rms_norm_weighted(s.R.data() + h * H,       nq_w + h * H, s.ple_qn.data() + h * H,  H, eps);
                    float dot = 0.0f;
                    for (int d = 0; d < H; ++d) dot += s.ple_key[h * H + d] * s.ple_qn[h * H + d];
                    const float sc = dot * gate_scale;
                    const float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
                    const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
                    gate[h] = sigmoidf(sgn * mag);
                    for (int d = 0; d < H; ++d) {
                        s.ple_gated[h * H + d] = s.ple_val[d] * gate[h];
                    }
                    rms_norm_weighted(s.ple_gated.data() + h * H, nc_w + h * H, s.ple_norm.data() + h * H, H, eps);
                }

                // Dilated causal conv1d (taps t-9, t-6, t-3, t -> hist[c*9 + 0, 3, 6] + norm[c])
                for (int c = 0; c < HCD; ++c) {
                    float* col = s.ple_hist.data() + static_cast<size_t>(c) * PleConsts::kHistory;
                    float sum = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        const float x = (k == 3) ? s.ple_norm[c] : col[3 * k];
                        sum += x * f16_to_f32(conv_w[c * 4 + k]);
                    }
                    const float act = siluf(sum);
                    s.R[c] += s.ple_gated[c] + act;
                    // Advance history column by 1
                    for (int r = 0; r + 1 < PleConsts::kHistory; ++r) col[r] = col[r + 1];
                    col[PleConsts::kHistory - 1] = s.ple_norm[c];
                }
                local_st.ple_ms += ms_since(t0);
            }

            const LayerWeights& lw = model_->layer(l);

            // --- Half 1: Attention / GDN mixer ---
            gr_read(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject);

            // DFlash2 target-layer tap: layer (l - 1)'s output is the mixed input entering layer l half 0
            if (taps && taps->out_taps && taps->target_layers) {
                for (int k = 0; k < taps->n_targets; ++k) {
                    if (taps->target_layers[k] + 1 == l) {
                        std::memcpy(taps->out_taps + static_cast<size_t>(k) * H,
                                    s.mixed.data(), static_cast<size_t>(H) * sizeof(float));
                    }
                }
            }

            if (!lw.is_qsa) {
                const auto t0 = Clock::now();
                run_gdn_layer(s, lw, cfg.gdn_ordinal(l));
                local_st.gdn_ms += ms_since(t0);
            } else {
                const auto t0 = Clock::now();
                run_qsa_layer(s, lw, cfg.qsa_ordinal(l), pos);
                local_st.qsa_ms += ms_since(t0);
            }
            gr_write();

            // --- Half 2: MoE FFN ---
            gr_read(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject);
            {
                const auto t0 = Clock::now();
                run_moe_layer(s, lw, l);
                local_st.moe_ms += ms_since(t0);
            }
            gr_write();
        }

        // Advance PLE prev-token window: prev[0] = oldest (t-2), prev[1] = newest (t-1)
        s.ple_prev[0] = s.ple_prev[1];
        s.ple_prev[1] = token_id;
        s.cur_pos = pos + 1;

        // 3. Output Head (only when caller wants logits or final-layer tap!)
        bool need_last_tap = false;
        int last_tap_k = -1;
        if (taps && taps->out_taps && taps->target_layers) {
            for (int k = 0; k < taps->n_targets; ++k) {
                if (taps->target_layers[k] + 1 == cfg.n_layers) {
                    need_last_tap = true;
                    last_tap_k = k;
                }
            }
        }
        if (out_logits != nullptr || need_last_tap) {
            const auto t0 = Clock::now();
            gr_read(model_->output_hc_norm, model_->output_hc_down, model_->output_hc_up, nullptr);
            if (need_last_tap && last_tap_k >= 0) {
                std::memcpy(taps->out_taps + static_cast<size_t>(last_tap_k) * H,
                            s.mixed.data(), static_cast<size_t>(H) * sizeof(float));
            }
            if (out_logits != nullptr) {
                gemv_i8(pool_, model_->lm_head, s.mixed.data(), out_logits);
            }
            local_st.head_ms += ms_since(t0);
        }

        local_st.total_ms = ms_since(t_all);
        if (stats) *stats = local_st;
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
        const TapCapture* taps = nullptr) override
    {
        StepStats agg{};
        const int tap_start = (taps && taps->out_taps && taps->max_rows > 0)
            ? std::max(0, n_tokens - taps->max_rows)
            : n_tokens;
        const size_t tap_row_stride = (taps && taps->n_targets > 0)
            ? static_cast<size_t>(taps->n_targets) * static_cast<size_t>(model_->config().n_embd)
            : 0;
        for (int i = 0; i < n_tokens; ++i) {
            float* logits_ptr = (i == n_tokens - 1) ? out_last_logits : nullptr;
            TapCapture row_tap{};
            const TapCapture* tap_ptr = nullptr;
            if (taps && taps->out_taps && i >= tap_start) {
                row_tap.target_layers = taps->target_layers;
                row_tap.n_targets = taps->n_targets;
                row_tap.max_rows = 1;
                row_tap.out_taps = taps->out_taps + static_cast<size_t>(i - tap_start) * tap_row_stride;
                tap_ptr = &row_tap;
            }
            StepStats st{};
            if (!forward_token(handle, tokens[i], pos0 + i, logits_ptr, &st, err, tap_ptr)) return false;
            agg.total_ms += st.total_ms;
            agg.embed_ms += st.embed_ms;
            agg.ple_ms   += st.ple_ms;
            agg.hc_ms    += st.hc_ms;
            agg.gdn_ms   += st.gdn_ms;
            agg.qsa_ms   += st.qsa_ms;
            agg.moe_ms   += st.moe_ms;
            agg.head_ms  += st.head_ms;
        }
        if (stats) *stats = agg;
        return true;
    }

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
        out_accepted = 0;
        if (n_tokens <= 0) return true;
        std::vector<float> logits(static_cast<size_t>(model_->config().vocab_size));
        const size_t tap_row_stride = (taps && taps->n_targets > 0)
            ? static_cast<size_t>(taps->n_targets) * static_cast<size_t>(model_->config().n_embd)
            : 0;
        for (int t = 0; t < n_tokens; ++t) {
            TapCapture row_tap{};
            const TapCapture* tap_ptr = nullptr;
            if (taps && taps->out_taps && t < taps->max_rows) {
                row_tap.target_layers = taps->target_layers;
                row_tap.n_targets = taps->n_targets;
                row_tap.max_rows = 1;
                row_tap.out_taps = taps->out_taps + static_cast<size_t>(t) * tap_row_stride;
                tap_ptr = &row_tap;
            }
            if (!forward_token(handle, tokens[t], pos0 + t, logits.data(), nullptr, err, tap_ptr)) {
                return false;
            }
            out_accepted = t + 1;
            if (!accept_cb(t, logits.data())) {
                break;
            }
        }
        return true;
    }

private:
    void run_gdn_layer(CpuSession& s, const LayerWeights& lw, int gdn_idx) {
        const auto& cfg = model_->config();
        const int C   = cfg.ssm_conv_ch;     // 8192
        const int S   = cfg.ssm_state_size;  // 128
        const int HK  = cfg.ssm_k_heads;     // 16
        const int HV  = cfg.ssm_v_heads;     // 32
        const float eps = cfg.rms_eps;

        // 1. qkv = attn_qkv @ mixed
        gemv_i8(pool_, lw.attn_qkv, s.mixed.data(), s.qkv.data());

        // 2. conv1d(k=4) + SiLU + L2-norm on Q (16 heads) and K (16 heads)
        float* conv_hist = s.gdn_conv[gdn_idx].data();
        const float* conv_w = static_cast<const float*>(lw.ssm_conv1d.data);
        const int qk_heads = 2 * HK; // 32 blocks of 128 = 4096 channels
        pool_.parallel_for(C / S, [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                float ss = 0.0f;
                for (int t = 0; t < S; ++t) {
                    const int c = b * S + t;
                    float* hs = conv_hist + c * 3;
                    const float x = s.qkv[c];
                    const float sum = hs[0] * conv_w[c * 4 + 0] + hs[1] * conv_w[c * 4 + 1]
                                    + hs[2] * conv_w[c * 4 + 2] + x     * conv_w[c * 4 + 3];
                    hs[0] = hs[1]; hs[1] = hs[2]; hs[2] = x;
                    const float y = siluf(sum);
                    s.h_gdn[c] = y;
                    if (b < qk_heads) ss += y * y;
                }
                if (b < qk_heads) {
                    const float inv = 1.0f / std::sqrt(ss + eps);
                    for (int t = 0; t < S; ++t) s.h_gdn[b * S + t] *= inv;
                }
            }
        });

        // 3. alpha, beta, gate
        gemv_bf16(pool_, static_cast<const uint16_t*>(lw.ssm_alpha.data), s.mixed.data(), s.alpha_buf.data(), cfg.n_embd, HV);
        gemv_bf16(pool_, static_cast<const uint16_t*>(lw.ssm_beta.data),  s.mixed.data(), s.beta_buf.data(),  cfg.n_embd, HV);
        const float* dt    = static_cast<const float*>(lw.ssm_dt_bias.data);
        const float* ssm_a = static_cast<const float*>(lw.ssm_a.data);
        for (int h = 0; h < HV; ++h) {
            s.beta_buf[h] = sigmoidf(s.beta_buf[h]);
            const float v = s.alpha_buf[h] + dt[h];
            const float sp = (v > 20.0f) ? v : std::log1p(std::exp(v));
            s.gate_buf[h] = sp * ssm_a[h];
        }

        // 4. z = attn_gate @ mixed
        gemv_i8(pool_, lw.attn_gate, s.mixed.data(), s.z_gdn.data());

        // 5. Fused GDN recurrence + output RMSNorm * ssm_norm * sigmoid(z)
        const float* q_ptr = s.h_gdn.data();
        const float* k_ptr = s.h_gdn.data() + HK * S;
        const float* v_ptr = s.h_gdn.data() + 2 * HK * S;
        const float* gamma = static_cast<const float*>(lw.ssm_norm.data);
        float* state = s.gdn_state[gdn_idx].data();
        const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(S));

        pool_.parallel_for(HV, [&](int h0, int h1) {
            float kv_col[128], o_head[128];
            for (int head = h0; head < h1; ++head) {
                const int qh = head % HK;
                const float* qh_p = q_ptr + qh * S;
                const float* kh_p = k_ptr + qh * S;
                const float* vh_p = v_ptr + head * S;
                const float g = std::exp(s.gate_buf[head]);
                const float beta = s.beta_buf[head];

                std::memset(kv_col, 0, sizeof(kv_col));
                for (int r = 0; r < S; ++r) {
                    const float kr = kh_p[r];
                    const float* srow = state + (static_cast<size_t>(r) * HV + head) * S;
                    for (int c = 0; c < S; ++c) kv_col[c] += srow[c] * kr;
                }
                float delta[128];
                for (int c = 0; c < S; ++c) delta[c] = (vh_p[c] - g * kv_col[c]) * beta;

                std::memset(o_head, 0, sizeof(o_head));
                for (int r = 0; r < S; ++r) {
                    const float kr = kh_p[r];
                    const float qr = qh_p[r];
                    float* srow = state + (static_cast<size_t>(r) * HV + head) * S;
                    for (int c = 0; c < S; ++c) {
                        const float nv = g * srow[c] + kr * delta[c];
                        srow[c] = nv;
                        o_head[c] += nv * qr;
                    }
                }
                float ss = 0.0f;
                for (int c = 0; c < S; ++c) {
                    o_head[c] *= inv_sqrt_s;
                    ss += o_head[c] * o_head[c];
                }
                const float scale = 1.0f / std::sqrt(ss / static_cast<float>(S) + eps);
                const float* zh = s.z_gdn.data() + head * S;
                float* yh = s.y_gdn.data() + head * S;
                for (int c = 0; c < S; ++c) {
                    yh[c] = o_head[c] * scale * gamma[c] * sigmoidf(zh[c]);
                }
            }
        });

        // 6. out = ssm_out @ y
        gemv_i8(pool_, lw.ssm_out, s.y_gdn.data(), s.block_out.data());
    }

    void run_qsa_layer(CpuSession& s, const LayerWeights& lw, int qsa_idx, int pos) {
        const auto& cfg = model_->config();
        QsaCpuState& qs = s.qsa[qsa_idx];
        const int NH  = cfg.n_heads;     // 16
        const int NKV = cfg.n_kv_heads;  // 2
        const int HD  = cfg.head_dim;    // 256
        const int ID  = cfg.idx_dim;     // 128
        const int IH  = cfg.idx_heads;   // 4
        const int R   = cfg.idx_block;   // 4
        const float eps = cfg.rms_eps;

        // 1. Indexer raw key, K, V, Q_full
        gemv_bf16(pool_, static_cast<const uint16_t*>(lw.idx_k_proj.data), s.mixed.data(), s.idx_raw.data(), cfg.n_embd, ID);
        gemv_i8(pool_, lw.attn_k, s.mixed.data(), s.k_cur.data());
        gemv_i8(pool_, lw.attn_v, s.mixed.data(), s.v_cur.data());
        gemv_i8(pool_, lw.attn_q, s.mixed.data(), s.q_full.data());

        // 2. Norm + RoPE K, append KV cache
        const float* kn_w = static_cast<const float*>(lw.attn_k_norm.data);
        for (int h = 0; h < NKV; ++h) {
            rms_norm_weighted(s.k_cur.data() + h * HD, kn_w, s.k_cur.data() + h * HD, HD, eps);
        }
        rope_apply_inplace(s.k_cur.data(), NKV, HD, cfg.rope_dim, cfg.rope_theta, pos);
        qs.append_kv(pos, s.k_cur.data(), s.v_cur.data());

        // 3. Indexer block-4 append (exact match to native_qsa_indexer_body.inc!)
        {
            const int slot = pos % R;
            float incoming[128];
            for (int d = 0; d < ID; ++d) {
                incoming[d] = f16_to_f32(f32_to_f16(s.idx_raw[d]));
                if (slot < R - 1) qs.idx_tail[slot * ID + d] = incoming[d];
            }
            if (pos == 0 || slot == R - 1) {
                float mean[128];
                for (int d = 0; d < ID; ++d) {
                    float sum = (pos == 0) ? incoming[d] : qs.idx_tail[d];
                    for (int j = 1; j < R; ++j) {
                        sum += (pos == 0 || j == R - 1) ? incoming[d] : qs.idx_tail[j * ID + d];
                    }
                    mean[d] = 0.25f * sum;
                }
                const float* ikn = static_cast<const float*>(lw.idx_k_norm.data);
                rms_norm_weighted(mean, ikn, mean, ID, eps);
                const int b = pos / R;
                const int rpos = (pos == 0) ? 0 : R * b;
                rope_apply_inplace(mean, 1, ID, cfg.rope_dim, cfg.rope_theta, rpos);
                std::memcpy(qs.idx_pooled.data() + static_cast<size_t>(b) * ID, mean, ID * sizeof(float));
                if (pos == 0) {
                    std::memcpy(qs.idx_dead.data(), mean, ID * sizeof(float));
                } else {
                    std::memcpy(qs.idx_pooled.data() + static_cast<size_t>(b + 1) * ID, qs.idx_dead.data(), ID * sizeof(float));
                }
            }
        }

        // 4. Split Q_full -> q_cur, norm + RoPE Q
        const float* qn_w = static_cast<const float*>(lw.attn_q_norm.data);
        for (int h = 0; h < NH; ++h) {
            std::memcpy(s.q_cur.data() + h * HD, s.q_full.data() + h * 2 * HD, HD * sizeof(float));
            rms_norm_weighted(s.q_cur.data() + h * HD, qn_w, s.q_cur.data() + h * HD, HD, eps);
        }
        rope_apply_inplace(s.q_cur.data(), NH, HD, cfg.rope_dim, cfg.rope_theta, pos);

        // 5. QSA block selection (if n_kv > 2048, select top-2048 cells via block-4 indexer!)
        const int n_kv = pos + 1;
        std::vector<int32_t> sel_ids;
        if (n_kv <= cfg.idx_top_k) {
            sel_ids.resize(n_kv);
            std::iota(sel_ids.begin(), sel_ids.end(), 0);
        } else {
            gemv_bf16(pool_, static_cast<const uint16_t*>(lw.idx_q_proj.data), s.mixed.data(), s.idx_q.data(), cfg.n_embd, IH * ID);
            const float* iqn = static_cast<const float*>(lw.idx_q_norm.data);
            for (int h = 0; h < IH; ++h) {
                rms_norm_weighted(s.idx_q.data() + h * ID, iqn, s.idx_q.data() + h * ID, ID, eps);
            }
            rope_apply_inplace(s.idx_q.data(), IH, ID, cfg.rope_dim, cfg.rope_theta, pos);

            const int n_bid = n_kv / R;
            std::vector<std::pair<float, int>> bscores(static_cast<size_t>(n_bid + 1));
            for (int b = 0; b <= n_bid; ++b) {
                const float* key = (b == n_bid) ? qs.idx_dead.data() : (qs.idx_pooled.data() + static_cast<size_t>(b) * ID);
                float score = 0.0f;
                for (int h = 0; h < IH; ++h) {
                    const float* qh = s.idx_q.data() + h * ID;
                    float dot = 0.0f;
                    for (int d = 0; d < ID; ++d) dot += key[d] * qh[d];
                    if (dot > 0.0f) score += dot;
                }
                if (b == n_bid && (n_kv % R) != 0) score += 1e9f;
                bscores[b] = {score, b};
            }
            std::stable_sort(bscores.begin(), bscores.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            sel_ids.reserve(cfg.idx_top_k);
            for (const auto& [sc, b] : bscores) {
                const int w = (b < n_bid) ? R : (n_kv - n_bid * R);
                for (int c = 0; c < w && static_cast<int>(sel_ids.size()) < cfg.idx_top_k; ++c) {
                    sel_ids.push_back(b * R + c);
                }
                if (static_cast<int>(sel_ids.size()) >= cfg.idx_top_k) break;
            }
            std::sort(sel_ids.begin(), sel_ids.end());
        }

        // 6. GQA Attention (16 Q heads -> 2 KV heads, scale = 1/sqrt(256) = 0.0625)
        // If KV is FWHT-rotated NVFP4, rotate Q in-place (<Hq, Hk> = <q, k>) and inverse-rotate output!
        if (qs.kv_fmt == KvFormat::NVFP4) {
            for (int h = 0; h < NH; ++h) fwht256_inplace(s.q_cur.data() + h * HD);
        }

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const int gqa_ratio = NH / NKV;
        const int n_sel = static_cast<int>(sel_ids.size());

        pool_.parallel_for(NH, [&](int h0, int h1) {
            std::vector<float> scores(n_sel);
            float kbuf[256], vbuf[256];
            for (int h = h0; h < h1; ++h) {
                const int kvh = h / gqa_ratio;
                const float* qh = s.q_cur.data() + h * HD;
                float* oh = s.attn_out.data() + h * HD;
                std::memset(oh, 0, HD * sizeof(float));

                float max_s = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < n_sel; ++i) {
                    qs.load_kv_row(sel_ids[i], kvh, kbuf, vbuf);
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qh[d] * kbuf[d];
                    const float sc = dot * attn_scale;
                    scores[i] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int i = 0; i < n_sel; ++i) {
                    scores[i] = std::exp(scores[i] - max_s);
                    sum_e += scores[i];
                }
                const float inv_e = 1.0f / sum_e;
                for (int i = 0; i < n_sel; ++i) {
                    const float w = scores[i] * inv_e;
                    qs.load_kv_row(sel_ids[i], kvh, kbuf, vbuf);
                    for (int d = 0; d < HD; ++d) oh[d] += w * vbuf[d];
                }
                if (qs.kv_fmt == KvFormat::NVFP4) fwht256_inplace(oh);

                // Sigmoid output gate from second half of q_full[h]
                const float* gh = s.q_full.data() + h * 2 * HD + HD;
                for (int d = 0; d < HD; ++d) oh[d] *= sigmoidf(gh[d]);
            }
        });

        // 7. Output projection
        gemv_i8(pool_, lw.attn_output, s.attn_out.data(), s.block_out.data());
    }

    void run_moe_layer(CpuSession& s, const LayerWeights& lw, int layer) {
        const auto& cfg = model_->config();
        const int H  = cfg.n_embd;          // 2048
        const int FF = cfg.moe_ff;          // 512
        const int NE = cfg.n_experts;       // 256
        const int K  = cfg.n_experts_used;  // 8

        // 1. Router: BF16 logits -> softmax over all 256 -> top-8 descending (tie by lower index) -> renorm
        gemv_bf16(pool_, static_cast<const uint16_t*>(lw.ffn_gate_inp.data), s.mixed.data(), s.router_logits.data(), H, NE);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < NE; ++e) max_l = std::max(max_l, s.router_logits[e]);
        float sum_p = 0.0f;
        for (int e = 0; e < NE; ++e) {
            s.router_logits[e] = std::exp(s.router_logits[e] - max_l);
            sum_p += s.router_logits[e];
        }
        const float inv_p = 1.0f / sum_p;
        int idx[256];
        for (int e = 0; e < NE; ++e) {
            s.router_logits[e] *= inv_p;
            idx[e] = e;
        }
        std::partial_sort(idx, idx + K, idx + NE, [&](int a, int b) {
            if (s.router_logits[a] != s.router_logits[b]) return s.router_logits[a] > s.router_logits[b];
            return a < b;
        });
        int top_ids[16];
        float top_w[16];
        float sel_sum = 0.0f;
        for (int j = 0; j < K; ++j) {
            top_ids[j] = idx[j];
            top_w[j]   = s.router_logits[idx[j]];
            sel_sum += top_w[j];
        }
        if (cfg.norm_topk) {
            const float inv_s = 1.0f / std::max(sel_sum, 6.103515625e-5f);
            for (int j = 0; j < K; ++j) top_w[j] *= inv_s;
        }

        // 2. Shared expert (INT8 gate/up/down + BF16 scalar sigmoid gate)
        gemv_i8(pool_, lw.ffn_gate_shexp, s.mixed.data(), s.shexp_gate.data());
        gemv_i8(pool_, lw.ffn_up_shexp,   s.mixed.data(), s.shexp_up.data());
        for (int i = 0; i < cfg.shared_ff; ++i) s.shexp_gate[i] = siluf(s.shexp_gate[i]) * s.shexp_up[i];
        gemv_i8(pool_, lw.ffn_down_shexp, s.shexp_gate.data(), s.shexp_out.data());
        const uint16_t* sg_w = static_cast<const uint16_t*>(lw.ffn_gate_inp_shexp.data);
        float sg_dot = 0.0f;
        for (int d = 0; d < H; ++d) sg_dot += bf16_to_f32(sg_w[d]) * s.mixed[d];
        const float sg = sigmoidf(sg_dot);
        for (int d = 0; d < H; ++d) s.shexp_out[d] *= sg;

        // 3. Routed NVFP4 experts (parallel across the 8 selected experts!)
        const size_t gu_row_bytes   = static_cast<size_t>(H / QK_NVFP4) * sizeof(BlockNvfp4);   // 1152
        const size_t gu_mat_bytes   = static_cast<size_t>(FF) * gu_row_bytes;                   // 589824
        const size_t down_row_bytes = static_cast<size_t>(FF / QK_NVFP4) * sizeof(BlockNvfp4);  // 288
        const size_t down_mat_bytes = static_cast<size_t>(H) * down_row_bytes;                  // 589824

        pool_.parallel_for(K, [&](int e0, int e1) {
            std::vector<uint8_t> blob_scratch;
            float ff_act[512];
            for (int j = e0; j < e1; ++j) {
                const uint8_t* blob = model_->expert_blob_ptr(layer, top_ids[j], blob_scratch);
                const uint8_t* w_gate = blob;
                const uint8_t* w_up   = blob + gu_mat_bytes;
                const uint8_t* w_down = blob + 2 * gu_mat_bytes;
                float trailer[4];
                std::memcpy(trailer, blob + 2 * gu_mat_bytes + down_mat_bytes, 16);
                const float s_gate = trailer[0];
                const float s_up   = trailer[1];
                const float s_down = trailer[2];

                for (int r = 0; r < FF; ++r) {
                    const float gv = nvfp4_row_dot(w_gate + r * gu_row_bytes, s.mixed.data(), H) * s_gate;
                    const float uv = nvfp4_row_dot(w_up   + r * gu_row_bytes, s.mixed.data(), H) * s_up;
                    ff_act[r] = siluf(gv) * uv;
                }
                float* part = s.exp_parts.data() + static_cast<size_t>(j) * H;
                for (int r = 0; r < H; ++r) {
                    part[r] = nvfp4_row_dot(w_down + r * down_row_bytes, ff_act, FF) * s_down;
                }
            }
        });

        // 4. Combine routed parts + plain shared expert (double accumulation, matching basalt!)
        for (int d = 0; d < H; ++d) {
            double acc = static_cast<double>(s.shexp_out[d]);
            for (int j = 0; j < K; ++j) {
                acc += static_cast<double>(top_w[j]) * static_cast<double>(s.exp_parts[static_cast<size_t>(j) * H + d]);
            }
            s.block_out[d] = static_cast<float>(acc);
        }
    }

    Qwen4Model* model_ = nullptr;
    ThreadPool pool_;
};

} // namespace

std::unique_ptr<ComputeBackend> create_cpu_backend(int n_threads) {
    return std::make_unique<CpuBackend>(n_threads);
}

} // namespace obsidian
