#include "obsidian/model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <thread>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace obsidian {

namespace {

uint64_t detect_system_ram() {
#ifdef __APPLE__
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) return mem;
    return 36ull << 30;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return static_cast<uint64_t>(ms.ullTotalPhys);
    return 32ull << 30;
#else
    return 32ull << 30;
#endif
}

} // namespace

double MemoryPlan::estimated_wired_gib() const {
    // Active GPU weights: experts (16.88) + dense_i8 (1.32) + head_i8 (0.47) + hc_fp8 (0.33) + dense (0.12) + embd (0.50) = 19.62 GiB
    double gib = 19.62;
    if (ple_resident_ram) gib += 10.73;
    else gib += static_cast<double>(ple_lru_bytes) / double(1ull << 30);

    // GDN recurrent state (30 layers * 32 * 128 * 128 * 4B = 60 MiB) + workspace (~180 MiB)
    gib += 0.25;

    // QSA KV cache (10 layers * 2 kv_heads * 256 head_dim * max_ctx)
    double bytes_per_cell_per_layer = 0.0;
    if (kv_format == KvFormat::NVFP4)      bytes_per_cell_per_layer = 2.0 * 2.0 * 144.0;          // 576 B/tok/layer -> 5.63 GiB @ 1M
    else if (kv_format == KvFormat::INT8)  bytes_per_cell_per_layer = 2.0 * 2.0 * (256.0 + 32.0); // 1152 B/tok/layer -> 11.25 GiB @ 1M
    else                                   bytes_per_cell_per_layer = 2.0 * 2.0 * 512.0;          // 2048 B/tok/layer -> 20.0 GiB @ 1M
    gib += (10.0 * bytes_per_cell_per_layer * static_cast<double>(max_ctx)) / double(1ull << 30);
    return gib;
}

std::string MemoryPlan::summary() const {
    char buf[512];
    const char* kv_s = (kv_format == KvFormat::NVFP4) ? "NVFP4-FWHT" : (kv_format == KvFormat::INT8 ? "INT8" : "FP16");
    char ple_buf[64];
    if (ple_resident_ram) {
        std::snprintf(ple_buf, sizeof(ple_buf), "RAM (10.73 GiB)");
    } else {
        std::snprintf(ple_buf, sizeof(ple_buf), "NVMe-LRU (%llu MiB, 1.1 KB/tok)",
                      static_cast<unsigned long long>(ple_lru_bytes >> 20));
    }
    std::snprintf(buf, sizeof(buf),
        "Profile=%dGB (host=%.1f GiB, wired_budget=%.1f GiB) | Experts=100%%-GPU (16.88 GiB) | "
        "PLE=%s | KV=%s max_ctx=%d (elastic start=%d) | EstWired=%.2f GiB",
        static_cast<int>(profile),
        static_cast<double>(system_ram_bytes) / double(1ull << 30),
        static_cast<double>(target_wired_budget) / double(1ull << 30),
        ple_buf,
        kv_s, max_ctx, kv_initial_cells, estimated_wired_gib());
    return buf;
}

MemoryPlan plan_memory_for_apple_silicon(const ModelConfig& cfg, MemProfile req, int requested_ctx, KvFormat req_kv) {
    MemoryPlan p;
    p.system_ram_bytes = detect_system_ram();
    const double ram_gib = static_cast<double>(p.system_ram_bytes) / double(1ull << 30);

    if (req == MemProfile::AUTO) {
        if      (ram_gib >= 96.0) p.profile = MemProfile::M5_128GB;
        else if (ram_gib >= 56.0) p.profile = MemProfile::M5_64GB;
        else if (ram_gib >= 42.0) p.profile = MemProfile::M5_48GB;
        else                      p.profile = MemProfile::M5_36GB;
    } else {
        p.profile = req;
    }

    p.experts_resident_gpu = true;
    p.use_mmap_zero_copy   = true;
    p.kv_format            = req_kv;

    if (p.profile == MemProfile::M5_36GB) {
        // 36 GB M5 Max (32-core GPU, 460 GB/s):
        // Default macOS wired GPU limit is ~27-28 GiB (30 GiB with sysctl iogpu.wired_limit_mb=30720).
        // Keep ALL 40x256 NVFP4 experts + dense + head (19.62 GiB) 100% resident on GPU!
        // Keep 10.73 GiB PLE on Apple NVMe with 128 MiB hot-row cache (only 1,152 B/tok!)
        // Use FWHT-rotated NVFP4 KV cache: 512K ctx = 2.8 GiB, 1M ctx = 5.6 GiB -> fits cleanly inside 28 GiB!
        p.target_wired_budget = 28ull << 30;
        p.ple_resident_ram    = false;
        p.ple_lru_bytes       = 256ull << 20;
        p.kv_format           = KvFormat::NVFP4;
        p.max_ctx             = (requested_ctx > 0) ? std::min(requested_ctx, cfg.max_ctx_train) : 524288;
        p.kv_initial_cells    = std::min(p.max_ctx, 16384);
    } else if (p.profile == MemProfile::M5_48GB) {
        // 48 GB M5 Max (40-core GPU, 614 GB/s):
        // Wired GPU budget ~38-40 GiB (42 GiB with sysctl).
        // Fits ALL 19.62 GiB active model + FULL 1M NVFP4 KV (5.63 GiB) + optional 10.73 GiB PLE in RAM (36.2 GiB total)!
        // Keeping PLE on NVMe-LRU (256 MiB) leaves 22+ GiB free for macOS/IDE/browser with identical speed!
        p.target_wired_budget = 38ull << 30;
        p.ple_resident_ram    = false; // optional --ple-ram turns on full 10.73 GiB RAM pin
        p.ple_lru_bytes       = 256ull << 20;
        p.max_ctx             = (requested_ctx > 0) ? std::min(requested_ctx, cfg.max_ctx_train) : 1048576;
        p.kv_initial_cells    = std::min(p.max_ctx, 65536);
    } else {
        // 64 GB / 128 GB M5 Max: everything 100% resident including PLE + 1M INT8 KV!
        p.target_wired_budget = (p.profile == MemProfile::M5_128GB) ? (108ull << 30) : (52ull << 30);
        p.ple_resident_ram    = true;
        p.kv_format           = (req_kv == KvFormat::FP16) ? KvFormat::FP16 : KvFormat::INT8;
        p.max_ctx             = (requested_ctx > 0) ? std::min(requested_ctx, cfg.max_ctx_train) : 1048576;
        p.kv_initial_cells    = std::min(p.max_ctx, 65536);
    }
    return p;
}

// ============================================================================
// PleReader (Layer-1 2-gram/3-gram hash + IQ4_NL 72-byte row gather)
// ============================================================================
void PleReader::compute_ngram_rows(int32_t token, const int32_t prev[2], const PleConsts& c, uint32_t out_rows[16]) {
    int64_t ctx[PleConsts::kNgramSize];
    ctx[0] = token;
    bool cut = false;
    // prev[0] = oldest (t-2), prev[1] = newest (t-1); matches basalt ngram_rows exactly!
    for (int s = 1; s < PleConsts::kNgramSize; ++s) {
        const int32_t t = cut ? -1 : prev[(PleConsts::kNgramSize - 1) - s];
        cut = cut || t < 0 || t == c.eos_token_id;
        ctx[s] = cut ? c.eos_token_id : t;
    }
    for (int n = 2; n <= PleConsts::kNgramSize; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * c.mult[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * c.mult[j];
        }
        const int base = (n - 2) * PleConsts::kHeadsPerNgram;
        for (int g = 0; g < PleConsts::kHeadsPerNgram; ++g) {
            const int h = base + g;
            out_rows[h] = static_cast<uint32_t>((mixed % c.vocab[h]) + c.offset[h]);
        }
    }
}

bool PleReader::init(const BasaltFile* file, const PleConsts& consts, bool resident_ram, size_t lru_bytes, std::string& err) {
    file_ = file;
    consts_ = consts;
    auto it = file->gguf_tensors().find("per_layer_token_embd.weight");
    if (it == file->gguf_tensors().end()) {
        err = "missing per_layer_token_embd.weight in .basalt gguf section";
        return false;
    }
    table_file_off_ = it->second.file_offset;
    n_rows_ = it->second.bytes / kRowBytes;

    if (resident_ram) {
        ram_table_.resize(static_cast<size_t>(it->second.bytes));
        if (!file->read_at(table_file_off_, ram_table_.data(), it->second.bytes, err)) {
            ram_table_.clear();
            return false;
        }
    } else {
        // Direct-mapped power-of-2 hot-row cache (e.g. 128 MiB -> 1,048,576 cached 72-byte rows!)
        size_t n_slots = 1;
        const size_t target = std::max<size_t>(lru_bytes / sizeof(CacheSlot), 4096);
        while ((n_slots << 1) <= target) n_slots <<= 1;
        cache_.assign(n_slots, CacheSlot{});
        cache_mask_ = static_cast<uint32_t>(n_slots - 1);
    }
    return true;
}

void PleReader::gather_token(int32_t token, const int32_t prev[2], float* out_2048) {
    uint32_t rows[PleConsts::kNumHeads];
    compute_ngram_rows(token, prev, consts_, rows);

    uint8_t raw[kRowBytes];
    std::string err;
    for (int h = 0; h < PleConsts::kNumHeads; ++h) {
        const uint32_t r = rows[h];
        float* dst = out_2048 + h * PleConsts::kHeadDim;
        if (r >= n_rows_) {
            std::memset(dst, 0, PleConsts::kHeadDim * sizeof(float));
            continue;
        }
        if (!ram_table_.empty()) {
            const uint8_t* ptr = ram_table_.data() + static_cast<size_t>(r) * kRowBytes;
            dequant_iq4_nl_row(ptr, dst, PleConsts::kHeadDim);
            hits_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        // Hash-indexed slot in hot-row cache
        const uint32_t slot = (r * 2654435761u) & cache_mask_;
        if (cache_[slot].row_id == r) {
            dequant_iq4_nl_row(cache_[slot].data, dst, PleConsts::kHeadDim);
            hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (file_->pread_at(table_file_off_ + static_cast<uint64_t>(r) * kRowBytes, raw, kRowBytes)) {
                cache_[slot].row_id = r;
                std::memcpy(cache_[slot].data, raw, kRowBytes);
                dequant_iq4_nl_row(raw, dst, PleConsts::kHeadDim);
            } else {
                std::memset(dst, 0, PleConsts::kHeadDim * sizeof(float));
            }
            misses_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void PleReader::gather_batch(const int32_t* tokens, int T, const int32_t prev[2], float* out_2048_x_T) {
    if (T <= 0) return;
    if (T == 1 || !ram_table_.empty()) {
        int32_t win[2] = {prev[0], prev[1]};
        for (int t = 0; t < T; ++t) {
            gather_token(tokens[t], win, out_2048_x_T + static_cast<size_t>(t) * 2048u);
            win[0] = win[1];
            win[1] = tokens[t];
        }
        return;
    }

    // 1. Compute all T * 16 n-gram row IDs and collect unique cache misses
    const size_t total = static_cast<size_t>(T) * PleConsts::kNumHeads;
    std::vector<uint32_t> all_rows(total);
    std::vector<uint32_t> miss_rows;
    miss_rows.reserve(total / 2);

    int32_t win[2] = {prev[0], prev[1]};
    for (int t = 0; t < T; ++t) {
        uint32_t* rptr = all_rows.data() + static_cast<size_t>(t) * PleConsts::kNumHeads;
        compute_ngram_rows(tokens[t], win, consts_, rptr);
        for (int h = 0; h < PleConsts::kNumHeads; ++h) {
            const uint32_t r = rptr[h];
            if (r < n_rows_) {
                const uint32_t slot = (r * 2654435761u) & cache_mask_;
                if (cache_[slot].row_id != r) {
                    miss_rows.push_back(r);
                }
            }
        }
        win[0] = win[1];
        win[1] = tokens[t];
    }

    // 2. Deduplicate & sort missing rows by ascending file offset -> parallel QD=12 NVMe pread!
    if (!miss_rows.empty()) {
        std::sort(miss_rows.begin(), miss_rows.end());
        miss_rows.erase(std::unique(miss_rows.begin(), miss_rows.end()), miss_rows.end());
        const size_t nm = miss_rows.size();
        std::vector<uint8_t> fetched(nm * kRowBytes);
        std::vector<uint8_t> fetched_ok(nm, 0);

        const size_t n_threads = (nm >= 48)
            ? std::min<size_t>(12u, std::max<size_t>(2u, nm / 16u))
            : 1u;

        auto worker = [&](size_t begin_i, size_t end_i) {
            for (size_t i = begin_i; i < end_i; ++i) {
                const uint32_t r = miss_rows[i];
                if (file_->pread_at(table_file_off_ + static_cast<uint64_t>(r) * kRowBytes,
                                    fetched.data() + i * kRowBytes, kRowBytes)) {
                    fetched_ok[i] = 1;
                }
            }
        };

        if (n_threads <= 1) {
            worker(0, nm);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(n_threads);
            const size_t chunk = (nm + n_threads - 1) / n_threads;
            for (size_t ti = 0; ti < n_threads; ++ti) {
                const size_t b = ti * chunk;
                const size_t e = std::min(nm, b + chunk);
                if (b < e) threads.emplace_back(worker, b, e);
            }
            for (auto& th : threads) th.join();
        }

        // Populate hot-row cache with fetched rows (single-threaded, zero locks)
        for (size_t i = 0; i < nm; ++i) {
            if (fetched_ok[i]) {
                const uint32_t r = miss_rows[i];
                const uint32_t slot = (r * 2654435761u) & cache_mask_;
                cache_[slot].row_id = r;
                std::memcpy(cache_[slot].data, fetched.data() + i * kRowBytes, kRowBytes);
            }
        }
        misses_.fetch_add(nm, std::memory_order_relaxed);
    }

    // 3. Dequantize all T * 16 rows directly from warm cache (with direct pread fallback on hash collision)
    uint64_t local_hits = 0;
    for (int t = 0; t < T; ++t) {
        const uint32_t* rptr = all_rows.data() + static_cast<size_t>(t) * PleConsts::kNumHeads;
        float* base_out = out_2048_x_T + static_cast<size_t>(t) * 2048u;
        for (int h = 0; h < PleConsts::kNumHeads; ++h) {
            const uint32_t r = rptr[h];
            float* dst = base_out + h * PleConsts::kHeadDim;
            if (r >= n_rows_) {
                std::memset(dst, 0, PleConsts::kHeadDim * sizeof(float));
                continue;
            }
            const uint32_t slot = (r * 2654435761u) & cache_mask_;
            if (cache_[slot].row_id == r) {
                dequant_iq4_nl_row(cache_[slot].data, dst, PleConsts::kHeadDim);
                ++local_hits;
            } else {
                uint8_t raw[kRowBytes];
                if (file_->pread_at(table_file_off_ + static_cast<uint64_t>(r) * kRowBytes, raw, kRowBytes)) {
                    cache_[slot].row_id = r;
                    std::memcpy(cache_[slot].data, raw, kRowBytes);
                    dequant_iq4_nl_row(raw, dst, PleConsts::kHeadDim);
                } else {
                    std::memset(dst, 0, PleConsts::kHeadDim * sizeof(float));
                }
            }
        }
    }
    hits_.fetch_add(local_hits, std::memory_order_relaxed);
}

// ============================================================================
// Qwen4Model loader
// ============================================================================
bool Qwen4Model::parse_config(std::string& err) {
    const JsonValue& m = file_.meta();
    if (auto* n = m.get("name")) cfg_.name = n->as_str();
    const JsonValue* kv = m.get("gguf_kv");
    if (!kv) { err = "meta missing gguf_kv"; return false; }

    auto gi = [&](const char* k, int def) -> int {
        const JsonValue* v = kv->get(k);
        return v ? static_cast<int>(v->as_i64(def)) : def;
    };
    auto gf = [&](const char* k, float def) -> float {
        const JsonValue* v = kv->get(k);
        return v ? static_cast<float>(v->as_f64(def)) : def;
    };

    if (auto* a = kv->get("general.architecture")) cfg_.architecture = a->as_str();
    if (cfg_.architecture != "qwen4exp") {
        err = "unsupported architecture '" + cfg_.architecture + "' (expected qwen4exp)";
        return false;
    }

    cfg_.n_layers        = gi("qwen4exp.block_count", 40);
    cfg_.n_embd          = gi("qwen4exp.embedding_length", 2048);
    cfg_.max_ctx_train   = gi("qwen4exp.context_length", 1048576);
    cfg_.hc              = gi("qwen4exp.hyper_connection.count", 4);
    cfg_.hc_lr           = gi("qwen4exp.hyper_connection.low_rank", 256);
    cfg_.rms_eps         = gf("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);

    cfg_.ssm_conv_kernel = gi("qwen4exp.ssm.conv_kernel", 4);
    cfg_.ssm_state_size  = gi("qwen4exp.ssm.state_size", 128);
    cfg_.ssm_k_heads     = gi("qwen4exp.ssm.group_count", 16);
    cfg_.ssm_v_heads     = gi("qwen4exp.ssm.time_step_rank", 32);
    cfg_.ssm_value_dim   = gi("qwen4exp.ssm.inner_size", 4096);
    cfg_.ssm_conv_ch     = 2 * cfg_.ssm_k_heads * cfg_.ssm_state_size + cfg_.ssm_value_dim;

    cfg_.qsa_interval    = gi("qwen4exp.full_attention_interval", 4);
    cfg_.n_heads         = gi("qwen4exp.attention.head_count", 16);
    cfg_.n_kv_heads      = gi("qwen4exp.attention.head_count_kv", 2);
    cfg_.head_dim        = gi("qwen4exp.attention.key_length", 256);
    cfg_.rope_dim        = gi("qwen4exp.rope.dimension_count", 64);
    cfg_.rope_theta      = gf("qwen4exp.rope.freq_base", 10000000.0f);
    cfg_.idx_heads       = gi("qwen4exp.attention.indexer.head_count", 4);
    cfg_.idx_dim         = gi("qwen4exp.attention.indexer.key_length", 128);
    cfg_.idx_top_k       = gi("qwen4exp.attention.indexer.top_k", 2048);
    cfg_.idx_block       = 4;

    cfg_.n_experts       = gi("qwen4exp.expert_count", 256);
    cfg_.n_experts_used  = gi("qwen4exp.expert_used_count", 8);
    cfg_.moe_ff          = gi("qwen4exp.expert_feed_forward_length", 512);
    cfg_.shared_ff       = gi("qwen4exp.expert_shared_feed_forward_length", 512);
    if (auto* nw = kv->get("qwen4exp.expert_weights_norm")) cfg_.norm_topk = nw->as_bool(true);

    if (auto* hi8 = m.get("head_i8")) {
        if (auto* o = hi8->get("out")) cfg_.vocab_size = static_cast<int>(o->as_i64(248320));
    }

    // PLE constants directly from gguf_kv
    cfg_.ple.eos_token_id = gi("qwen4exp.ple.eos_token_id", 248044);
    if (auto* arr = kv->get("qwen4exp.ple.layer_multipliers")) {
        const auto& a = arr->as_array();
        for (int i = 0; i < PleConsts::kNgramSize && i < static_cast<int>(a.size()); ++i)
            cfg_.ple.mult[i] = a[i].as_u64();
    }
    if (auto* arr = kv->get("qwen4exp.ple.head_vocab_sizes")) {
        const auto& a = arr->as_array();
        for (int i = 0; i < PleConsts::kNumHeads && i < static_cast<int>(a.size()); ++i)
            cfg_.ple.vocab[i] = a[i].as_u64();
    }
    if (auto* arr = kv->get("qwen4exp.ple.head_offsets")) {
        const auto& a = arr->as_array();
        for (int i = 0; i < PleConsts::kNumHeads && i < static_cast<int>(a.size()); ++i)
            cfg_.ple.offset[i] = a[i].as_u64();
    }
    return true;
}

bool Qwen4Model::bind_weights(std::string& err) {
    auto get_dense = [&](const std::string& name, DenseTensorView& out) -> bool {
        auto it = file_.dense_index().find(name);
        if (it == file_.dense_index().end() || it->second.bytes == 0) {
            err = "missing dense tensor: " + name;
            return false;
        }
        out.data = dense_ptr_ + it->second.offset;
        out.section_off = it->second.offset;
        out.bytes = it->second.bytes;
        out.kind = it->second.kind;
        out.ne0 = it->second.ne0;
        out.ne1 = it->second.ne1;
        return true;
    };

    auto get_i8 = [&](const std::string& name, I8MatrixView& out) -> bool {
        auto it = file_.dense_i8().find(name);
        if (it == file_.dense_i8().end()) {
            err = "missing dense_i8 tensor: " + name;
            return false;
        }
        out.codes  = reinterpret_cast<const int8_t*>(dense_i8_ptr_ + it->second.codes_offset);
        out.scales = reinterpret_cast<const float*>(dense_i8_ptr_ + it->second.scales_offset);
        out.codes_section_off  = it->second.codes_offset;
        out.scales_section_off = it->second.scales_offset;
        out.n_in  = static_cast<int>(it->second.n_in);
        out.n_out = static_cast<int>(it->second.n_out);
        return true;
    };

    auto get_fp8 = [&](const std::string& name, Fp8MatrixView& out) -> bool {
        auto it = file_.hc_fp8().find(name);
        if (it == file_.hc_fp8().end()) {
            err = "missing hc_fp8 tensor: " + name;
            return false;
        }
        out.codes  = hc_fp8_ptr_ + it->second.codes_offset;
        out.scales = reinterpret_cast<const uint16_t*>(hc_fp8_ptr_ + it->second.scales_offset);
        out.codes_section_off  = it->second.codes_offset;
        out.scales_section_off = it->second.scales_offset;
        out.rows = static_cast<int>(it->second.rows);
        out.cols = static_cast<int>(it->second.cols);
        return true;
    };

    // PLE weights (layer 1)
    if (!get_dense("blk.1.ple_key.weight",        ple_w_.key))        return false;
    if (!get_dense("blk.1.ple_value.weight",      ple_w_.value))      return false;
    if (!get_dense("blk.1.ple_norm_key.weight",   ple_w_.norm_key))   return false;
    if (!get_dense("blk.1.ple_norm_query.weight", ple_w_.norm_query)) return false;
    if (!get_dense("blk.1.ple_norm_conv.weight",  ple_w_.norm_conv))  return false;
    if (!get_dense("blk.1.ple_conv1d.weight",     ple_w_.conv1d_f16)) return false;

    // Output head
    if (!get_dense("output_hc_norm.weight", output_hc_norm)) return false;
    if (!get_fp8("output_hc_down.weight",   output_hc_down)) return false;
    if (!get_fp8("output_hc_up.weight",     output_hc_up))   return false;

    const JsonValue* hi8 = file_.meta().get("head_i8");
    if (!hi8) { err = "missing meta.head_i8"; return false; }
    lm_head.codes  = reinterpret_cast<const int8_t*>(head_i8_ptr_);
    lm_head.scales = reinterpret_cast<const float*>(head_i8_ptr_ + hi8->get("scales_offset")->as_u64());
    lm_head.codes_section_off  = 0;
    lm_head.scales_section_off = hi8->get("scales_offset")->as_u64();
    lm_head.n_in  = static_cast<int>(hi8->get("in")->as_i64());
    lm_head.n_out = static_cast<int>(hi8->get("out")->as_i64());

    // Per-layer weights
    layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        LayerWeights& lw = layers_[l];
        lw.is_qsa = cfg_.is_qsa(l);
        const std::string p = "blk." + std::to_string(l) + ".";

        if (!get_dense(p + "hc_attn_norm.weight",   lw.hc_attn_norm))   return false;
        if (!get_fp8  (p + "hc_attn_down.weight",   lw.hc_attn_down))   return false;
        if (!get_fp8  (p + "hc_attn_up.weight",     lw.hc_attn_up))     return false;
        if (!get_dense(p + "hc_attn_inject.weight", lw.hc_attn_inject)) return false;

        if (!get_dense(p + "hc_ffn_norm.weight",    lw.hc_ffn_norm))    return false;
        if (!get_fp8  (p + "hc_ffn_down.weight",    lw.hc_ffn_down))    return false;
        if (!get_fp8  (p + "hc_ffn_up.weight",      lw.hc_ffn_up))      return false;
        if (!get_dense(p + "hc_ffn_inject.weight",  lw.hc_ffn_inject))  return false;

        if (!lw.is_qsa) {
            if (!get_i8   (p + "attn_qkv.weight",   lw.attn_qkv))    return false;
            if (!get_i8   (p + "attn_gate.weight",  lw.attn_gate))   return false;
            if (!get_i8   (p + "ssm_out.weight",    lw.ssm_out))     return false;
            if (!get_dense(p + "ssm_alpha.weight",  lw.ssm_alpha))   return false;
            if (!get_dense(p + "ssm_beta.weight",   lw.ssm_beta))    return false;
            if (!get_dense(p + "ssm_conv1d.weight", lw.ssm_conv1d))  return false;
            if (!get_dense(p + "ssm_norm.weight",   lw.ssm_norm))    return false;
            if (!get_dense(p + "ssm_dt.bias",       lw.ssm_dt_bias)) return false;
            if (!get_dense(p + "ssm_a",             lw.ssm_a))       return false;
        } else {
            if (!get_i8   (p + "attn_q.weight",          lw.attn_q))      return false;
            if (!get_i8   (p + "attn_k.weight",          lw.attn_k))      return false;
            if (!get_i8   (p + "attn_v.weight",          lw.attn_v))      return false;
            if (!get_i8   (p + "attn_output.weight",     lw.attn_output)) return false;
            if (!get_dense(p + "attn_q_norm.weight",     lw.attn_q_norm)) return false;
            if (!get_dense(p + "attn_k_norm.weight",     lw.attn_k_norm)) return false;
            if (!get_dense(p + "indexer.q_proj.weight",  lw.idx_q_proj))  return false;
            if (!get_dense(p + "indexer.k_proj.weight",  lw.idx_k_proj))  return false;
            if (!get_dense(p + "indexer.q_norm.weight",  lw.idx_q_norm))  return false;
            if (!get_dense(p + "indexer.k_norm.weight",  lw.idx_k_norm))  return false;
        }

        if (!get_dense(p + "ffn_gate_inp.weight",       lw.ffn_gate_inp))       return false;
        if (!get_dense(p + "ffn_gate_inp_shexp.weight", lw.ffn_gate_inp_shexp)) return false;
        if (!get_i8   (p + "ffn_gate_shexp.weight",     lw.ffn_gate_shexp))     return false;
        if (!get_i8   (p + "ffn_up_shexp.weight",       lw.ffn_up_shexp))       return false;
        if (!get_i8   (p + "ffn_down_shexp.weight",     lw.ffn_down_shexp))     return false;

        if (l < static_cast<int>(file_.expert_layers().size())) {
            lw.experts_section_off = file_.expert_layers()[l].offset;
            lw.expert_blob_bytes   = file_.expert_layers()[l].blob_bytes;
        } else {
            err = "missing experts.layout for layer " + std::to_string(l);
            return false;
        }
    }
    return true;
}

bool Qwen4Model::load(const std::string& basalt_path, const MemoryPlan& plan, std::string& err) {
    plan_ = plan;
    if (!file_.open(basalt_path, err)) return false;
    if (!parse_config(err)) return false;

    const BasaltSection* s_dense    = file_.find_section("dense");
    const BasaltSection* s_dense_i8 = file_.find_section("dense_i8");
    const BasaltSection* s_hc_fp8   = file_.find_section("hc_fp8");
    const BasaltSection* s_head_i8  = file_.find_section("head_i8");
    const BasaltSection* s_experts  = file_.find_section("experts");
    if (!s_dense || !s_dense_i8 || !s_hc_fp8 || !s_head_i8 || !s_experts) {
        err = "missing required sections (dense, dense_i8, hc_fp8, head_i8, experts)";
        return false;
    }

    dense_bytes_    = s_dense->size;
    dense_i8_bytes_ = s_dense_i8->size;
    hc_fp8_bytes_   = s_hc_fp8->size;
    head_i8_bytes_  = s_head_i8->size;
    experts_bytes_  = s_experts->size;
    experts_file_off_ = s_experts->offset;

    if (plan_.use_mmap_zero_copy && file_.map_readonly(err)) {
        const uint8_t* base = file_.mmap_base();
        dense_ptr_    = base + s_dense->offset;
        dense_i8_ptr_ = base + s_dense_i8->offset;
        hc_fp8_ptr_   = base + s_hc_fp8->offset;
        head_i8_ptr_  = base + s_head_i8->offset;
        experts_ptr_  = base + s_experts->offset;
    } else {
        if (!file_.read_section("dense", dense_buf_, err)) return false;
        if (!file_.read_section("dense_i8", dense_i8_buf_, err)) return false;
        if (!file_.read_section("hc_fp8", hc_fp8_buf_, err)) return false;
        if (!file_.read_section("head_i8", head_i8_buf_, err)) return false;
        dense_ptr_    = dense_buf_.data();
        dense_i8_ptr_ = dense_i8_buf_.data();
        hc_fp8_ptr_   = hc_fp8_buf_.data();
        head_i8_ptr_  = head_i8_buf_.data();
        experts_ptr_  = nullptr; // read via pread on demand if mmap unavailable
    }

    // Load token_embd.weight (Q8_0, 515 MiB)
    auto it_emb = file_.gguf_tensors().find("token_embd.weight");
    if (it_emb == file_.gguf_tensors().end()) {
        err = "missing token_embd.weight in gguf section";
        return false;
    }
    token_embd_.resize(static_cast<size_t>(it_emb->second.bytes));
    if (!file_.read_at(it_emb->second.file_offset, token_embd_.data(), it_emb->second.bytes, err)) return false;

    if (!ple_reader_.init(&file_, cfg_.ple, plan_.ple_resident_ram, plan_.ple_lru_bytes, err)) return false;
    return bind_weights(err);
}

const uint8_t* Qwen4Model::expert_blob_ptr(int layer, int expert_id, std::vector<uint8_t>& scratch) const {
    const LayerWeights& lw = layers_[layer];
    const uint64_t rel = lw.experts_section_off + static_cast<uint64_t>(expert_id) * lw.expert_blob_bytes;
    if (experts_ptr_) {
        return experts_ptr_ + rel;
    }
    scratch.resize(static_cast<size_t>(lw.expert_blob_bytes));
    std::string err;
    file_.read_at(experts_file_off_ + rel, scratch.data(), lw.expert_blob_bytes, err);
    return scratch.data();
}

} // namespace obsidian
