#include "obsidian/dflash2.hpp"

#include "obsidian/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace obsidian {

namespace {

inline float siluf(float x) {
    return x / (1.0f + std::exp(-x));
}

inline void rms_norm_raw(const float* x, const float* w, float* out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

inline void apply_rope_neox_f32(float* v, int head_dim, int pos, const float* inv_freq) {
    const int half = head_dim / 2;
    const float fp = static_cast<float>(pos);
    for (int i = 0; i < half; ++i) {
        const float ang = fp * inv_freq[i];
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        const float x0 = v[i];
        const float x1 = v[i + half];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

inline float dot_q8_0_row(const uint8_t* row_ptr, const float* x, int K) {
    const int nb = K / QK_Q8_0;
    const auto* blks = reinterpret_cast<const BlockQ8_0*>(row_ptr);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = f16_to_f32(blks[b].d);
        const int8_t* q = blks[b].qs;
        const float* xb = x + b * QK_Q8_0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int j = 0; j < 32; j += 4) {
            s0 += static_cast<float>(q[j + 0]) * xb[j + 0];
            s1 += static_cast<float>(q[j + 1]) * xb[j + 1];
            s2 += static_cast<float>(q[j + 2]) * xb[j + 2];
            s3 += static_cast<float>(q[j + 3]) * xb[j + 3];
        }
        acc += d * ((s0 + s1) + (s2 + s3));
    }
    return acc;
}

inline float dot_bf16_row(const uint16_t* row_ptr, const float* x, int K) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    for (; k + 3 < K; k += 4) {
        s0 += bf16_to_f32(row_ptr[k + 0]) * x[k + 0];
        s1 += bf16_to_f32(row_ptr[k + 1]) * x[k + 1];
        s2 += bf16_to_f32(row_ptr[k + 2]) * x[k + 2];
        s3 += bf16_to_f32(row_ptr[k + 3]) * x[k + 3];
    }
    float acc = (s0 + s1) + (s2 + s3);
    for (; k < K; ++k) acc += bf16_to_f32(row_ptr[k]) * x[k];
    return acc;
}

inline float dot_i8_row(const int8_t* row_ptr, float scale, const float* x, int K) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    for (; k + 3 < K; k += 4) {
        s0 += static_cast<float>(row_ptr[k + 0]) * x[k + 0];
        s1 += static_cast<float>(row_ptr[k + 1]) * x[k + 1];
        s2 += static_cast<float>(row_ptr[k + 2]) * x[k + 2];
        s3 += static_cast<float>(row_ptr[k + 3]) * x[k + 3];
    }
    float acc = (s0 + s1) + (s2 + s3);
    for (; k < K; ++k) acc += static_cast<float>(row_ptr[k]) * x[k];
    return acc * scale;
}

template <typename Fn>
void parallel_range(int total, int n_threads, Fn&& fn) {
    if (n_threads <= 1 || total <= 32) {
        fn(0, total);
        return;
    }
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

} // namespace

bool Dflash2Drafter::load(const Qwen4Model& model, int n_threads, std::string& err) {
    loaded_ = false;
    model_ = &model;
    n_embd_ = model.config().n_embd;
    vocab_size_ = model.config().vocab_size;
    n_threads_ = n_threads > 0 ? n_threads : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    const auto& bf = model.file();
    const auto* sec = bf.find_section("dflash2");
    if (!sec) {
        err = "dflash2: section 'dflash2' not present in basalt pack";
        return false;
    }
    section_bytes_ = sec->size;
    if (bf.mmap_base() != nullptr) {
        section_base_ = bf.mmap_base() + sec->offset;
    } else {
        owned_section_.resize(static_cast<size_t>(sec->size));
        if (!bf.read_at(sec->offset, owned_section_.data(), sec->size, err)) return false;
        section_base_ = owned_section_.data();
    }
    if (!section_base_ || section_bytes_ == 0) {
        err = "dflash2: empty section";
        return false;
    }

    const auto* df = bf.meta().get("dflash2");
    if (!df || !df->is_object()) {
        err = "dflash2: meta.dflash2 missing";
        return false;
    }
    const auto* tens = df->get("tensors");
    if (!tens || !tens->is_object()) {
        err = "dflash2: meta.dflash2.tensors missing";
        return false;
    }

    cfg_.layers     = static_cast<int>(df->get("layers")->as_i64(5));
    cfg_.block      = static_cast<int>(df->get("block")->as_i64(8));
    cfg_.mask_id    = static_cast<int>(df->get("mask_token_id")->as_i64(248077));
    cfg_.window     = static_cast<int>(df->get("window")->as_i64(2048));
    cfg_.n_head     = static_cast<int>(df->get("heads")->as_i64(16));
    cfg_.n_kv       = static_cast<int>(df->get("kv_heads")->as_i64(2));
    cfg_.head_dim   = static_cast<int>(df->get("head_dim")->as_i64(128));
    cfg_.ff         = static_cast<int>(df->get("ff")->as_i64(6144));
    cfg_.conv_group = static_cast<int>(df->get("conv_group")->as_i64(16));
    cfg_.rank       = static_cast<int>(df->get("rank")->as_i64(256));
    cfg_.top_k      = static_cast<int>(df->get("top_k")->as_i64(16));
    cfg_.rope_theta = static_cast<float>(df->get("rope_theta")->as_f64(1e7));
    cfg_.eps        = static_cast<float>(df->get("eps")->as_f64(1e-6));
    cfg_.causal     = df->get("causal") ? df->get("causal")->as_bool(true) : true;

    cfg_.target_layers.clear();
    if (const auto* tl = df->get("target_layers"); tl && tl->is_array()) {
        for (const auto& item : tl->as_array()) {
            cfg_.target_layers.push_back(static_cast<int>(item.as_i64(0)));
        }
    }
    if (cfg_.target_layers.empty()) {
        err = "dflash2: target_layers is empty";
        return false;
    }

    auto load_mat = [&](const std::string& name, int rows, int cols, Dflash2Mat& out) -> bool {
        const auto* t = tens->get(name);
        if (!t || !t->is_object()) { err = "dflash2: missing tensor " + name; return false; }
        const uint64_t off = static_cast<uint64_t>(t->get("offset")->as_i64(0));
        const uint64_t bytes = static_cast<uint64_t>(t->get("bytes")->as_i64(0));
        const std::string ty = (t->get("type") && t->get("type")->is_string()) ? t->get("type")->as_str() : "BF16";
        if (off + bytes > section_bytes_) { err = "dflash2: out of bounds tensor " + name; return false; }
        out.data = section_base_ + off;
        out.section_off = off;
        out.rows = rows;
        out.cols = cols;
        if (ty == "Q8_0") {
            out.type = Dflash2WeightType::Q8_0;
        } else if (ty == "BF16") {
            out.type = Dflash2WeightType::BF16;
        } else {
            err = "dflash2: unsupported tensor type " + ty + " for " + name;
            return false;
        }
        return true;
    };

    auto load_f32_from_bf16 = [&](const std::string& name, int elems, std::vector<float>& out, uint64_t& out_off) -> bool {
        const auto* t = tens->get(name);
        if (!t || !t->is_object()) { err = "dflash2: missing tensor " + name; return false; }
        const uint64_t off = static_cast<uint64_t>(t->get("offset")->as_i64(0));
        const uint64_t bytes = static_cast<uint64_t>(t->get("bytes")->as_i64(0));
        if (bytes < static_cast<uint64_t>(elems) * 2 || off + bytes > section_bytes_) {
            err = "dflash2: invalid BF16 vector " + name;
            return false;
        }
        out_off = off;
        const auto* src = reinterpret_cast<const uint16_t*>(section_base_ + off);
        out.resize(static_cast<size_t>(elems));
        for (int i = 0; i < elems; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(src[i]);
        return true;
    };

    const int N = n_embd_;
    const int NT = static_cast<int>(cfg_.target_layers.size());
    const int AQ = cfg_.n_head * cfg_.head_dim;
    const int KV = cfg_.n_kv * cfg_.head_dim;
    const int groups = N / cfg_.conv_group;

    if (!load_mat("fc.weight", N, N * NT, fc_)) return false;
    if (!load_f32_from_bf16("hidden_norm.weight", N, hidden_norm_, hidden_norm_off_)) return false;
    if (!load_f32_from_bf16("norm.weight", N, norm_, norm_off_)) return false;
    if (!load_mat("candidate_selector.hidden_projection.weight", cfg_.rank, N, sel_h_)) return false;

    {
        const auto* tp = tens->get("candidate_selector.predecessor_codebook");
        const auto* ts = tens->get("candidate_selector.successor_codebook");
        if (!tp || !ts) { err = "dflash2: selector codebooks missing"; return false; }
        const uint64_t po = static_cast<uint64_t>(tp->get("offset")->as_i64(0));
        const uint64_t so = static_cast<uint64_t>(ts->get("offset")->as_i64(0));
        const uint64_t need = static_cast<uint64_t>(vocab_size_) * static_cast<uint64_t>(cfg_.rank) * 2;
        if (po + need > section_bytes_ || so + need > section_bytes_) {
            err = "dflash2: selector codebook out of range";
            return false;
        }
        pred_cb_off_ = po;
        succ_cb_off_ = so;
        pred_cb_ = reinterpret_cast<const uint16_t*>(section_base_ + po);
        succ_cb_ = reinterpret_cast<const uint16_t*>(section_base_ + so);
    }

    layers_.resize(static_cast<size_t>(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& D = layers_[static_cast<size_t>(l)];
        if (!load_mat(p + "self_attn.q_proj.weight", AQ, N, D.q)) return false;
        if (!load_mat(p + "self_attn.k_proj.weight", KV, N, D.k)) return false;
        if (!load_mat(p + "self_attn.v_proj.weight", KV, N, D.v)) return false;
        if (!load_mat(p + "self_attn.o_proj.weight", N, AQ, D.o)) return false;
        if (!load_mat(p + "mlp.gate_proj.weight", cfg_.ff, N, D.gate)) return false;
        if (!load_mat(p + "mlp.up_proj.weight", cfg_.ff, N, D.up)) return false;
        if (!load_mat(p + "mlp.down_proj.weight", N, cfg_.ff, D.down)) return false;
        if (!load_mat(p + "attention_conv.kernel_projection.weight", 4 * groups, N, D.conv_a)) return false;
        if (!load_mat(p + "mlp_conv.kernel_projection.weight", 4 * groups, N, D.conv_f)) return false;
        if (!load_f32_from_bf16(p + "input_layernorm.weight", N, D.attn_norm, D.attn_norm_off)) return false;
        if (!load_f32_from_bf16(p + "post_attention_layernorm.weight", N, D.post_norm, D.post_norm_off)) return false;
        if (!load_f32_from_bf16(p + "self_attn.q_norm.weight", cfg_.head_dim, D.q_norm, D.q_norm_off)) return false;
        if (!load_f32_from_bf16(p + "self_attn.k_norm.weight", cfg_.head_dim, D.k_norm, D.k_norm_off)) return false;
        if (!load_f32_from_bf16(p + "attention_conv.base_kernel", 4 * N, D.base_a, D.base_a_off)) return false;
        if (!load_f32_from_bf16(p + "mlp_conv.base_kernel", 4 * N, D.base_f, D.base_f_off)) return false;
    }

    // Optional compact draft vocabulary shortlist
    draft_vocab_.clear();
    vocab_present_.assign(static_cast<size_t>(vocab_size_), 0);
    if (const auto* dv = bf.find_section("mtp/draft_vocab"); dv && dv->size >= 4) {
        std::vector<uint8_t> dv_buf;
        const uint32_t* ptr = nullptr;
        if (bf.mmap_base() != nullptr) {
            ptr = reinterpret_cast<const uint32_t*>(bf.mmap_base() + dv->offset);
        } else {
            dv_buf.resize(static_cast<size_t>(dv->size));
            std::string derr;
            if (bf.read_at(dv->offset, dv_buf.data(), dv->size, derr)) {
                ptr = reinterpret_cast<const uint32_t*>(dv_buf.data());
            }
        }
        if (ptr) {
            const size_t n = static_cast<size_t>(dv->size / 4);
            draft_vocab_.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                if (ptr[i] < static_cast<uint32_t>(vocab_size_) && !vocab_present_[ptr[i]]) {
                    vocab_present_[ptr[i]] = 1;
                    draft_vocab_.push_back(ptr[i]);
                }
            }
        }
    }
    active_vocab_ = draft_vocab_;

    // Precompute RoPE inverse frequencies and mask token embedding
    inv_freq_.resize(static_cast<size_t>(cfg_.head_dim / 2));
    for (int i = 0; i < cfg_.head_dim / 2; ++i) {
        inv_freq_[static_cast<size_t>(i)] = static_cast<float>(
            std::pow(static_cast<double>(cfg_.rope_theta), -2.0 * static_cast<double>(i) / static_cast<double>(cfg_.head_dim)));
    }
    mask_emb_.resize(static_cast<size_t>(N));
    {
        const size_t row_bytes = static_cast<size_t>(N / QK_Q8_0) * sizeof(BlockQ8_0);
        dequant_q8_0_row(model.token_embd_ptr() + static_cast<size_t>(cfg_.mask_id) * row_bytes, mask_emb_.data(), N);
    }

    cap_ = cfg_.window + 64;
    ring_k_.resize(static_cast<size_t>(cfg_.layers));
    ring_v_.resize(static_cast<size_t>(cfg_.layers));
    for (int l = 0; l < cfg_.layers; ++l) {
        ring_k_[static_cast<size_t>(l)].assign(static_cast<size_t>(cap_) * KV, 0);
        ring_v_[static_cast<size_t>(l)].assign(static_cast<size_t>(cap_) * KV, 0);
    }

    reset();
    loaded_ = true;
    return true;
}

void Dflash2Drafter::reset() {
    min_pos_ = 0;
    has_committed_ = false;
    for (auto& rk : ring_k_) std::fill(rk.begin(), rk.end(), 0);
    for (auto& rv : ring_v_) std::fill(rv.begin(), rv.end(), 0);
    if (!draft_vocab_.empty()) {
        std::fill(vocab_present_.begin(), vocab_present_.end(), 0);
        for (uint32_t id : draft_vocab_) vocab_present_[id] = 1;
        active_vocab_ = draft_vocab_;
    }
}

void Dflash2Drafter::note_context_tokens(const int32_t* ids, int count) {
    if (draft_vocab_.empty() || !ids || count <= 0) return;
    for (int i = 0; i < count; ++i) {
        const int32_t id = ids[i];
        if (id >= 0 && id < vocab_size_ && !vocab_present_[static_cast<size_t>(id)]) {
            vocab_present_[static_cast<size_t>(id)] = 1;
            active_vocab_.push_back(static_cast<uint32_t>(id));
        }
    }
}

void Dflash2Drafter::matvec(const Dflash2Mat& w, const float* x, float* y) const {
    const int R = w.rows;
    const int K = w.cols;
    if (w.type == Dflash2WeightType::Q8_0) {
        const size_t rb = static_cast<size_t>(K / QK_Q8_0) * sizeof(BlockQ8_0);
        parallel_range(R, n_threads_, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                y[r] = dot_q8_0_row(w.data + static_cast<size_t>(r) * rb, x, K);
            }
        });
    } else {
        const auto* wp = reinterpret_cast<const uint16_t*>(w.data);
        parallel_range(R, n_threads_, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                y[r] = dot_bf16_row(wp + static_cast<size_t>(r) * K, x, K);
            }
        });
    }
}

void Dflash2Drafter::matmul(const Dflash2Mat& w, const float* X, float* Y, int T) const {
    const int R = w.rows;
    const int K = w.cols;
    if (w.type == Dflash2WeightType::Q8_0) {
        const size_t rb = static_cast<size_t>(K / QK_Q8_0) * sizeof(BlockQ8_0);
        parallel_range(R, n_threads_, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const uint8_t* rp = w.data + static_cast<size_t>(r) * rb;
                for (int t = 0; t < T; ++t) {
                    Y[static_cast<size_t>(t) * R + r] = dot_q8_0_row(rp, X + static_cast<size_t>(t) * K, K);
                }
            }
        });
    } else {
        const auto* wp = reinterpret_cast<const uint16_t*>(w.data);
        parallel_range(R, n_threads_, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* rp = wp + static_cast<size_t>(r) * K;
                for (int t = 0; t < T; ++t) {
                    Y[static_cast<size_t>(t) * R + r] = dot_bf16_row(rp, X + static_cast<size_t>(t) * K, K);
                }
            }
        });
    }
}

void Dflash2Drafter::commit(const float* taps, int n_tokens, int pos0) {
    if (!loaded_ || !taps || n_tokens <= 0) return;
    const int N = n_embd_;
    const int KV = cfg_.n_kv * cfg_.head_dim;
    const int HD = cfg_.head_dim;

    if (!has_committed_) {
        min_pos_ = pos0;
        has_committed_ = true;
    } else {
        min_pos_ = std::min(min_pos_, pos0);
    }

    std::vector<float> ctx(static_cast<size_t>(n_tokens) * N);
    std::vector<float> ctx_n(static_cast<size_t>(n_tokens) * N);
    matmul(fc_, taps, ctx.data(), n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        rms_norm_raw(ctx.data() + static_cast<size_t>(t) * N, hidden_norm_.data(),
                     ctx_n.data() + static_cast<size_t>(t) * N, N, cfg_.eps);
    }

    std::vector<float> kb(static_cast<size_t>(n_tokens) * KV);
    std::vector<float> vb(static_cast<size_t>(n_tokens) * KV);
    for (int l = 0; l < cfg_.layers; ++l) {
        const auto& D = layers_[static_cast<size_t>(l)];
        matmul(D.k, ctx_n.data(), kb.data(), n_tokens);
        matmul(D.v, ctx_n.data(), vb.data(), n_tokens);

        auto& rk = ring_k_[static_cast<size_t>(l)];
        auto& rv = ring_v_[static_cast<size_t>(l)];
        for (int t = 0; t < n_tokens; ++t) {
            const int p = pos0 + t;
            const int slot = p % cap_;
            float* kt = kb.data() + static_cast<size_t>(t) * KV;
            const float* vt = vb.data() + static_cast<size_t>(t) * KV;
            uint16_t* dst_k = rk.data() + static_cast<size_t>(slot) * KV;
            uint16_t* dst_v = rv.data() + static_cast<size_t>(slot) * KV;
            for (int h = 0; h < cfg_.n_kv; ++h) {
                float kn[128];
                rms_norm_raw(kt + h * HD, D.k_norm.data(), kn, HD, cfg_.eps);
                apply_rope_neox_f32(kn, HD, p, inv_freq_.data());
                for (int d = 0; d < HD; ++d) {
                    dst_k[h * HD + d] = f32_to_f16(kn[d]);
                    dst_v[h * HD + d] = f32_to_f16(vt[h * HD + d]);
                }
            }
        }
    }
}

void Dflash2Drafter::draft(
    int32_t anchor,
    int pos,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_conf)
{
    const int B = cfg_.block;
    const int D1 = B - 1;
    out_ids.assign(static_cast<size_t>(D1), 0);
    out_conf.assign(static_cast<size_t>(D1), 0.0f);
    if (!loaded_) return;

    note_context_tokens(&anchor, 1);

    const int N = n_embd_;
    const int AQ = cfg_.n_head * cfg_.head_dim;
    const int KV = cfg_.n_kv * cfg_.head_dim;
    const int HD = cfg_.head_dim;
    const int groups = N / cfg_.conv_group;
    const int g_ratio = cfg_.n_head / cfg_.n_kv;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> x(static_cast<size_t>(B) * N);
    // Row 0 = anchor embedding, rows 1..B-1 = mask token embedding
    {
        const size_t row_bytes = static_cast<size_t>(N / QK_Q8_0) * sizeof(BlockQ8_0);
        dequant_q8_0_row(model_->token_embd_ptr() + static_cast<size_t>(anchor) * row_bytes, x.data(), N);
        for (int t = 1; t < B; ++t) {
            std::memcpy(x.data() + static_cast<size_t>(t) * N, mask_emb_.data(), static_cast<size_t>(N) * sizeof(float));
        }
    }

    std::vector<float> xn(static_cast<size_t>(B) * N);
    std::vector<float> dyn(static_cast<size_t>(B) * 4 * groups);
    std::vector<float> conv_out(static_cast<size_t>(B) * N);
    std::vector<float> q(static_cast<size_t>(B) * AQ);
    std::vector<float> kb(static_cast<size_t>(B) * KV);
    std::vector<float> vb(static_cast<size_t>(B) * KV);
    std::vector<float> attn_out(static_cast<size_t>(B) * AQ);
    std::vector<float> tmp(static_cast<size_t>(B) * N);
    std::vector<float> gate(static_cast<size_t>(B) * cfg_.ff);
    std::vector<float> up(static_cast<size_t>(B) * cfg_.ff);

    auto run_dyn_conv2 = [&](const float* in, const float* d_ptr, int d_off, const float* base, float* out, bool add) {
        const int ld = 4 * groups;
        for (int t = 0; t < B; ++t) {
            const float* dr = d_ptr + static_cast<size_t>(t) * ld + d_off;
            const float* xt = in + static_cast<size_t>(t) * N;
            const float* xp = (t > 0) ? (in + static_cast<size_t>(t - 1) * N) : nullptr;
            float* ot = out + static_cast<size_t>(t) * N;
            for (int c = 0; c < N; ++c) {
                const int g = c / cfg_.conv_group;
                float acc = (base[c] + dr[g]) * xt[c];
                if (t > 0) acc += (base[N + c] + dr[groups + g]) * xp[c];
                if (add) ot[c] += acc;
                else ot[c] = acc;
            }
        }
    };

    const int eff_min_pos = has_committed_ ? std::min(min_pos_, pos) : pos;

    for (int l = 0; l < cfg_.layers; ++l) {
        const auto& D = layers_[static_cast<size_t>(l)];
        auto& rk = ring_k_[static_cast<size_t>(l)];
        auto& rv = ring_v_[static_cast<size_t>(l)];

        // --- Attention half ---
        for (int t = 0; t < B; ++t) {
            rms_norm_raw(x.data() + static_cast<size_t>(t) * N, D.attn_norm.data(),
                         xn.data() + static_cast<size_t>(t) * N, N, cfg_.eps);
        }
        matmul(D.conv_a, xn.data(), dyn.data(), B);
        run_dyn_conv2(xn.data(), dyn.data(), 0, D.base_a.data(), conv_out.data(), false);

        matmul(D.q, conv_out.data(), q.data(), B);
        matmul(D.k, conv_out.data(), kb.data(), B);
        matmul(D.v, conv_out.data(), vb.data(), B);

        // Q/K norm + NeoX RoPE + write block K/V into ring at pos..pos+B-1
        for (int t = 0; t < B; ++t) {
            const int p = pos + t;
            const int slot = p % cap_;
            for (int h = 0; h < cfg_.n_head; ++h) {
                float* qh = q.data() + static_cast<size_t>(t) * AQ + h * HD;
                rms_norm_raw(qh, D.q_norm.data(), qh, HD, cfg_.eps);
                apply_rope_neox_f32(qh, HD, p, inv_freq_.data());
            }
            uint16_t* dst_k = rk.data() + static_cast<size_t>(slot) * KV;
            uint16_t* dst_v = rv.data() + static_cast<size_t>(slot) * KV;
            for (int h = 0; h < cfg_.n_kv; ++h) {
                float* kh = kb.data() + static_cast<size_t>(t) * KV + h * HD;
                const float* vh = vb.data() + static_cast<size_t>(t) * KV + h * HD;
                rms_norm_raw(kh, D.k_norm.data(), kh, HD, cfg_.eps);
                apply_rope_neox_f32(kh, HD, p, inv_freq_.data());
                for (int d = 0; d < HD; ++d) {
                    dst_k[h * HD + d] = f32_to_f16(kh[d]);
                    dst_v[h * HD + d] = f32_to_f16(vh[d]);
                }
            }
        }

        // GQA sliding-window attention (parallel over B * n_head)
        parallel_range(B * cfg_.n_head, n_threads_, [&](int idx0, int idx1) {
            for (int idx = idx0; idx < idx1; ++idx) {
                const int t = idx / cfg_.n_head;
                const int h = idx % cfg_.n_head;
                const int kvh = h / g_ratio;
                const float* qh = q.data() + static_cast<size_t>(t) * AQ + h * HD;
                float* oh = attn_out.data() + static_cast<size_t>(t) * AQ + h * HD;

                const int hi = cfg_.causal ? (pos + t + 1) : (pos + B);
                const int lo = std::max(eff_min_pos, (pos + t + 1) - cfg_.window);
                float acc[128] = {};
                float m = -std::numeric_limits<float>::infinity();
                float lsum = 0.0f;
                for (int p = lo; p < hi; ++p) {
                    const int slot = p % cap_;
                    const uint16_t* kp = rk.data() + static_cast<size_t>(slot) * KV + kvh * HD;
                    const uint16_t* vp = rv.data() + static_cast<size_t>(slot) * KV + kvh * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qh[d] * f16_to_f32(kp[d]);
                    const float sc = dot * inv_sqrt_hd;
                    const float m_new = std::max(m, sc);
                    const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - m_new);
                    const float w = std::exp(sc - m_new);
                    lsum = lsum * alpha + w;
                    for (int d = 0; d < HD; ++d) acc[d] = acc[d] * alpha + w * f16_to_f32(vp[d]);
                    m = m_new;
                }
                const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
                for (int d = 0; d < HD; ++d) oh[d] = acc[d] * inv_l;
            }
        });

        matmul(D.o, attn_out.data(), tmp.data(), B);
        run_dyn_conv2(tmp.data(), dyn.data(), 2 * groups, D.base_a.data() + 2 * N, x.data(), true);

        // --- MLP half ---
        for (int t = 0; t < B; ++t) {
            rms_norm_raw(x.data() + static_cast<size_t>(t) * N, D.post_norm.data(),
                         xn.data() + static_cast<size_t>(t) * N, N, cfg_.eps);
        }
        matmul(D.conv_f, xn.data(), dyn.data(), B);
        run_dyn_conv2(xn.data(), dyn.data(), 0, D.base_f.data(), conv_out.data(), false);

        matmul(D.gate, conv_out.data(), gate.data(), B);
        matmul(D.up, conv_out.data(), up.data(), B);
        for (size_t i = 0; i < static_cast<size_t>(B) * cfg_.ff; ++i) {
            gate[i] = siluf(gate[i]) * up[i];
        }
        matmul(D.down, gate.data(), tmp.data(), B);
        run_dyn_conv2(tmp.data(), dyn.data(), 2 * groups, D.base_f.data() + 2 * N, x.data(), true);
    }

    // Final norm on rows 1..B-1
    std::vector<float> x_fin(static_cast<size_t>(D1) * N);
    for (int p = 0; p < D1; ++p) {
        rms_norm_raw(x.data() + static_cast<size_t>(p + 1) * N, norm_.data(),
                     x_fin.data() + static_cast<size_t>(p) * N, N, cfg_.eps);
    }

    // Selector hidden projection: [D1, rank]
    std::vector<float> selh(static_cast<size_t>(D1) * cfg_.rank);
    matmul(sel_h_, x_fin.data(), selh.data(), D1);

    // Top-K candidate log-probabilities via target `head_i8`
    const auto& head = model_->lm_head;
    const int K = cfg_.top_k;
    const bool use_shortlist = !active_vocab_.empty();
    const int scored_n = use_shortlist ? static_cast<int>(active_vocab_.size()) : vocab_size_;

    struct Cand { int32_t id; float lp; };
    std::vector<std::vector<Cand>> top_cands(static_cast<size_t>(D1));

    // Compute per-row logits over scored vocabulary and keep exact top-K + logsumexp
    const int nt = std::max(1, n_threads_);
    struct PartialRow {
        float max_v = -std::numeric_limits<float>::infinity();
        double sum_exp = 0.0;
        std::vector<Cand> top;
    };
    std::vector<std::vector<PartialRow>> partials(static_cast<size_t>(nt), std::vector<PartialRow>(static_cast<size_t>(D1)));

    parallel_range(nt, nt, [&](int tid0, int tid1) {
        for (int tid = tid0; tid < tid1; ++tid) {
            const int chunk = (scored_n + nt - 1) / nt;
            const int i0 = tid * chunk;
            const int i1 = std::min(scored_n, i0 + chunk);
            auto& pr = partials[static_cast<size_t>(tid)];
            for (int p = 0; p < D1; ++p) {
                pr[static_cast<size_t>(p)].top.assign(static_cast<size_t>(K), {-1, -std::numeric_limits<float>::infinity()});
            }
            for (int i = i0; i < i1; ++i) {
                const int32_t tok_id = use_shortlist ? static_cast<int32_t>(active_vocab_[static_cast<size_t>(i)]) : i;
                const int8_t* wrow = head.codes + static_cast<size_t>(tok_id) * N;
                const float wscale = head.scales[static_cast<size_t>(tok_id)];
                for (int p = 0; p < D1; ++p) {
                    const float lg = dot_i8_row(wrow, wscale, x_fin.data() + static_cast<size_t>(p) * N, N);
                    auto& rp = pr[static_cast<size_t>(p)];
                    if (lg > rp.max_v) {
                        if (rp.max_v > -std::numeric_limits<float>::infinity()) {
                            rp.sum_exp *= std::exp(static_cast<double>(rp.max_v - lg));
                        }
                        rp.max_v = lg;
                        rp.sum_exp += 1.0;
                    } else {
                        rp.sum_exp += std::exp(static_cast<double>(lg - rp.max_v));
                    }
                    // Maintain min-entry in top-K
                    int min_j = 0;
                    float min_v = rp.top[0].lp;
                    for (int j = 1; j < K; ++j) {
                        if (rp.top[static_cast<size_t>(j)].lp < min_v) {
                            min_v = rp.top[static_cast<size_t>(j)].lp;
                            min_j = j;
                        }
                    }
                    if (lg > min_v) {
                        rp.top[static_cast<size_t>(min_j)] = {tok_id, lg};
                    }
                }
            }
        }
    });

    // Merge thread partials into final top-K log-probabilities per position
    for (int p = 0; p < D1; ++p) {
        float gmax = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < nt; ++t) gmax = std::max(gmax, partials[static_cast<size_t>(t)][static_cast<size_t>(p)].max_v);
        double gsum = 0.0;
        std::vector<Cand> merged;
        merged.reserve(static_cast<size_t>(nt * K));
        for (int t = 0; t < nt; ++t) {
            const auto& rp = partials[static_cast<size_t>(t)][static_cast<size_t>(p)];
            if (rp.max_v > -std::numeric_limits<float>::infinity()) {
                gsum += rp.sum_exp * std::exp(static_cast<double>(rp.max_v - gmax));
            }
            for (const auto& c : rp.top) {
                if (c.id >= 0) merged.push_back(c);
            }
        }
        const float lse = gmax + static_cast<float>(std::log(std::max(gsum, 1e-30)));
        std::sort(merged.begin(), merged.end(), [](const Cand& a, const Cand& b) { return a.lp > b.lp; });
        if (static_cast<int>(merged.size()) > K) merged.resize(static_cast<size_t>(K));
        for (auto& c : merged) c.lp -= lse;
        top_cands[static_cast<size_t>(p)] = std::move(merged);
    }

    // Candidate path walk using predecessor/successor rank-256 bilinear selector
    int32_t prev = anchor;
    for (int p = 0; p < D1; ++p) {
        const auto& cands = top_cands[static_cast<size_t>(p)];
        if (cands.empty()) {
            out_ids[static_cast<size_t>(p)] = 0;
            out_conf[static_cast<size_t>(p)] = 0.0f;
            prev = -1;
            continue;
        }
        const float* hp = selh.data() + static_cast<size_t>(p) * cfg_.rank;
        const uint16_t* pr = (prev >= 0 && prev < vocab_size_) ? (pred_cb_ + static_cast<size_t>(prev) * cfg_.rank) : nullptr;

        std::vector<float> scores(cands.size(), -std::numeric_limits<float>::infinity());
        int best = 0;
        float best_s = -std::numeric_limits<float>::infinity();
        for (size_t k = 0; k < cands.size(); ++k) {
            float v = 0.0f;
            if (pr && cands[k].id >= 0 && cands[k].id < vocab_size_) {
                const uint16_t* sr = succ_cb_ + static_cast<size_t>(cands[k].id) * cfg_.rank;
                for (int r = 0; r < cfg_.rank; ++r) {
                    const float ph = bf16_to_f32(pr[r]) * hp[r];
                    v += ph * bf16_to_f32(sr[r]);
                }
            }
            scores[k] = cands[k].lp + v;
            if (scores[k] > best_s) { best_s = scores[k]; best = static_cast<int>(k); }
        }
        float z = 0.0f;
        for (float sc : scores) z += std::exp(sc - best_s);
        out_ids[static_cast<size_t>(p)] = cands[static_cast<size_t>(best)].id;
        out_conf[static_cast<size_t>(p)] = (z > 0.0f) ? (1.0f / z) : 0.0f;
        prev = out_ids[static_cast<size_t>(p)];
    }
}

} // namespace obsidian
