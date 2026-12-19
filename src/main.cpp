#include "obsidian/config.hpp"
#include "obsidian/engine.hpp"
#include "obsidian/server.hpp"
#include "obsidian/simd_dot.hpp"
#include "obsidian/vision.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fstream>
#include <thread>
#include <vector>

using namespace obsidian;

static constexpr const char* kObsidianVersion = "0.13.0";

static void print_usage() {
    std::printf(
        "Obsidian %s - Apple Silicon Metal Inference Engine (.basalt v2 native)\n"
        "Usage:\n"
        "  obsidian doctor  [<model.basalt>]\n"
        "  obsidian inspect <model.basalt>\n"
        "  obsidian vision  <model.basalt> [--image file.ppm|file.bmp]\n"
        "  obsidian run     <model.basalt> --prompt \"...\" [options]\n"
        "  obsidian serve   [<model.basalt>] [--config configs/m5max_36gb.json] [options]\n"
        "\nOptions:\n"
        "  --config <file.json>     Load Basalt-style JSON run configuration\n"
        "  --profile 36g|48g|64g|auto  Apple Silicon memory profile (default: auto)\n"
        "  --kv nvfp4|int8|fp16     KV cache quantization (default: nvfp4)\n"
        "  --ctx <N>                Max context length (default: 524288)\n"
        "  --slots <N>              Concurrent prefix-cached KV slots (default: 2)\n"
        "  --dflash2 / --no-dflash2 Enable/disable DFlash2 block-8 speculative drafter (default: on)\n"
        "  --host <addr>            Server bind host (default: 127.0.0.1)\n"
        "  --port <N>               Server port (default: 8089)\n"
        "  --model-name <name>      Served model ID (default: qwen4-35b-a3b)\n"
        "  --max-tokens <N>         Max generation tokens for `run` (default: 128)\n"
        "  --temp <F>               Sampling temperature (default: 0.7, 0 = greedy)\n"
        "  --stop <str>             Stop sequence (repeatable)\n"
        "  --greedy                 Deterministic argmax decoding\n"
        "  --no-think               Disable <think> reasoning block\n"
        "  --cpu                    Force CPU reference backend\n"
        "  --threads <N>            CPU worker threads (default: auto)\n"
        "  --version                Print version and build capabilities\n",
        kObsidianVersion
    );
}

static MemProfile parse_profile(const std::string& s) {
    if (s == "36g" || s == "36gb") return MemProfile::M5_36GB;
    if (s == "48g" || s == "48gb") return MemProfile::M5_48GB;
    if (s == "64g" || s == "64gb") return MemProfile::M5_64GB;
    if (s == "128g" || s == "128gb") return MemProfile::M5_128GB;
    return MemProfile::AUTO;
}

static KvFormat parse_kv(const std::string& s) {
    if (s == "fp16") return KvFormat::FP16;
    if (s == "int8" || s == "i8") return KvFormat::INT8;
    return KvFormat::NVFP4;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") {
        print_usage();
        return 0;
    }
    if (cmd == "-v" || cmd == "--version") {
        std::printf("obsidian %s | backend=%s | cpu_simd=%s | threads=%u\n",
                    kObsidianVersion,
#ifdef OBSIDIAN_HAS_METAL
                    "Apple Metal 3.1/3.2 + C++20",
#else
                    "CPU Reference + C++20",
#endif
                    simd_isa_name(),
                    std::thread::hardware_concurrency());
        return 0;
    }

    if (cmd == "doctor") {
#ifdef OBSIDIAN_HAS_METAL
        print_metal_doctor_report();
#else
        std::printf("Obsidian Hardware Doctor (CPU Reference Build)\n");
        std::printf("  Active SIMD ISA        : %s\n", simd_isa_name());
        std::printf("  Hardware Threads       : %u\n", std::thread::hardware_concurrency());
#endif
        ModelConfig cfg;
        auto p36 = plan_memory_for_apple_silicon(cfg, MemProfile::M5_36GB, 524288, KvFormat::NVFP4);
        auto p48 = plan_memory_for_apple_silicon(cfg, MemProfile::M5_48GB, 1048576, KvFormat::NVFP4);
        std::printf("  36 GB M5 Max Plan      : %s\n", p36.summary().c_str());
        std::printf("  48 GB M5 Max Plan      : %s\n", p48.summary().c_str());
        if (argc >= 3 && argv[2][0] != '-') {
            BasaltFile bf;
            std::string err;
            if (!bf.open(argv[2], err)) {
                std::fprintf(stderr, "  Model Integrity Check  : FAIL (%s)\n", err.c_str());
                return 1;
            }
            const bool has_df = (bf.find_section("dflash2") != nullptr);
            const bool has_vis = (bf.find_section("vision/mmproj") != nullptr);
            std::printf("  Model Integrity Check  : PASS (%s, %.2f GiB, %zu sections, dflash2=%s, vision=%s)\n",
                        argv[2], static_cast<double>(bf.file_size()) / double(1ull << 30),
                        bf.sections().size(), has_df ? "yes" : "no", has_vis ? "yes" : "no");
        }
        return 0;
    }

    if (cmd == "inspect") {
        if (argc < 3) { print_usage(); return 1; }
        BasaltFile bf;
        std::string err;
        if (!bf.open(argv[2], err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        std::printf("Basalt v2 pack: %s (%.2f GiB, %zu sections)\n",
                    argv[2], static_cast<double>(bf.file_size()) / double(1ull << 30), bf.sections().size());
        for (const auto& s : bf.sections()) {
            std::printf("  %-24s off=0x%010llx  size=%10.2f MiB\n",
                        s.name.c_str(), static_cast<unsigned long long>(s.offset),
                        static_cast<double>(s.size) / double(1ull << 20));
        }
        ModelConfig cfg;
        auto p36 = plan_memory_for_apple_silicon(cfg, MemProfile::M5_36GB, 524288, KvFormat::NVFP4);
        auto p48 = plan_memory_for_apple_silicon(cfg, MemProfile::M5_48GB, 1048576, KvFormat::NVFP4);
        std::printf("\nApple Silicon M5 Max Fit Plans:\n");
        std::printf("  36 GB M5 Max (512K NVFP4 KV): %s\n", p36.summary().c_str());
        std::printf("  48 GB M5 Max (1M   NVFP4 KV): %s\n", p48.summary().c_str());
        return 0;
    }

    if (cmd == "vision") {
        if (argc < 3) { print_usage(); return 1; }
        BasaltFile bf;
        std::string err;
        if (!bf.open(argv[2], err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        VisionEncoder ve;
        if (!ve.load_from_basalt(bf, 0, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        const auto& vc = ve.config();
        std::printf("Vision mmproj loaded (%zu tensors, %.1f MiB):\n",
                    ve.tensor_count(), static_cast<double>(ve.mmproj_bytes()) / double(1ull << 20));
        std::printf("  projector=%s | layers=%d | embd=%d | ffn=%d | heads=%d | patch=%d | merge=%d | proj=%d\n",
                    vc.projector_type.c_str(), vc.layers, vc.embd, vc.ffn, vc.heads, vc.patch_size, vc.merge_size, vc.proj_dim);
        std::string img_path;
        for (int i = 3; i + 1 < argc; ++i) {
            if (std::string(argv[i]) == "--image") img_path = argv[i + 1];
        }
        if (!img_path.empty()) {
            RgbImage img;
            if (!load_rgb_image_file(img_path, img, err)) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 1;
            }
            EncodedImage enc;
            if (!ve.encode_rgb(img, enc, err, 65536)) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 1;
            }
            double l2 = 0.0;
            for (float v : enc.embeddings) l2 += static_cast<double>(v) * static_cast<double>(v);
            std::printf("Encoded %s (%dx%d -> grid %dx%d -> %d visual tokens x %d, L2=%.3f)\n",
                        img_path.c_str(), img.width, img.height, enc.grid_w, enc.grid_h,
                        enc.n_tokens, vc.proj_dim, std::sqrt(l2 / std::max<size_t>(1, enc.embeddings.size())));
        }
        return 0;
    }

    RunConfig rc;
    std::string prompt_str = "Hello! Explain in one sentence why Apple Silicon Unified Memory is great for Mixture-of-Experts models.";
    SamplingParams sp;
    sp.max_tokens = 128;
    bool enable_thinking = true;

    // First pass: check for --config so explicit CLI flags can override config file values
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config") {
            std::string cerr;
            if (!load_run_config_json(argv[i + 1], rc, cerr)) {
                std::fprintf(stderr, "ERROR: %s\n", cerr.c_str());
                return 1;
            }
            enable_thinking = rc.server.enable_thinking;
        }
    }

    int arg_start = 2;
    if (argc >= 3 && argv[2][0] != '-') {
        rc.model_path = argv[2];
        arg_start = 3;
    }

    for (int i = arg_start; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) { ++i; }
        else if (a == "--prompt" && i + 1 < argc) { prompt_str = argv[++i]; }
        else if (a == "--profile" && i + 1 < argc) { rc.profile = parse_profile(argv[++i]); }
        else if (a == "--kv" && i + 1 < argc) { rc.kv_format = parse_kv(argv[++i]); }
        else if (a == "--ctx" && i + 1 < argc) { rc.max_ctx = std::atoi(argv[++i]); }
        else if (a == "--slots" && i + 1 < argc) { rc.slots = std::atoi(argv[++i]); }
        else if (a == "--max-tokens" && i + 1 < argc) { sp.max_tokens = std::atoi(argv[++i]); }
        else if (a == "--temp" && i + 1 < argc) { sp.temperature = std::strtof(argv[++i], nullptr); if (sp.temperature <= 0.0f) sp.greedy = true; }
        else if (a == "--stop" && i + 1 < argc) { sp.stop.push_back(argv[++i]); }
        else if (a == "--greedy") { sp.greedy = true; sp.temperature = 0.0f; }
        else if (a == "--no-think") { enable_thinking = false; rc.server.enable_thinking = false; }
        else if (a == "--dflash2") { rc.use_dflash2 = true; }
        else if (a == "--no-dflash2") { rc.use_dflash2 = false; }
        else if (a == "--cpu") { rc.force_cpu = true; }
        else if (a == "--threads" && i + 1 < argc) { rc.cpu_threads = std::atoi(argv[++i]); }
        else if (a == "--host" && i + 1 < argc) { rc.server.host = argv[++i]; }
        else if (a == "--port" && i + 1 < argc) { rc.server.port = std::atoi(argv[++i]); }
        else if (a == "--model-name" && i + 1 < argc) { rc.server.served_model = argv[++i]; }
    }

    if (rc.model_path.empty()) {
        std::fprintf(stderr, "ERROR: missing model path (pass <model.basalt> or --config <file.json>)\n");
        print_usage();
        return 1;
    }

    ObsidianEngine engine;
    std::string err;
    std::printf("[obsidian] Loading %s ...\n", rc.model_path.c_str());
    std::fflush(stdout);
    if (!engine.init(rc.model_path, rc.profile, rc.max_ctx, rc.kv_format, rc.force_cpu, rc.cpu_threads, err, rc.use_dflash2, (cmd == "serve" ? rc.slots : 1), rc.audio_mmproj_path)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }
    std::printf("[obsidian] Ready | backend=%s | dflash2=%s | vision=%s | audio=%s | %s\n",
                engine.backend().name().c_str(),
                engine.dflash2_active() ? (engine.dflash2_on_gpu() ? "gpu" : "cpu") : "off",
                engine.vision_active() ? (engine.vision_on_gpu() ? "gpu" : "cpu") : "off",
                engine.audio_active() ? "gpu" : "off",
                engine.plan().summary().c_str());
    std::fflush(stdout);

    if (cmd == "run") {
        const std::string formatted = engine.tokenizer().format_chat(
            "You are a concise, helpful assistant.", {{"user", prompt_str}}, true, enable_thinking);
        const auto ids = engine.tokenizer().encode(formatted, true);
        std::printf("[obsidian] Prompt tokens: %zu\n\n", ids.size());
        std::fflush(stdout);

        GenerateResult res;
        if (!engine.generate(ids, sp, [](int32_t, const std::string& piece) -> bool {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                return true;
            }, res, err)) {
            std::fprintf(stderr, "\nERROR: %s\n", err.c_str());
            return 1;
        }
        const double pps = res.prefill_ms > 0 ? (res.prompt_tokens * 1000.0 / res.prefill_ms) : 0.0;
        const double tps = res.decode_ms > 0 ? (res.generated_tokens * 1000.0 / res.decode_ms) : 0.0;
        std::printf("\n\n[obsidian] Done | pp=%d (%.1f tok/s, %.1f ms) | tg=%d (%.2f tok/s, %.1f ms)",
                    res.prompt_tokens, pps, res.prefill_ms, res.generated_tokens, tps, res.decode_ms);
        if (res.spec_rounds > 0) {
            std::printf(" | dflash2=%.2f tok/round (%d rounds, draft=%.1f ms)",
                        res.spec_avg_accepted, res.spec_rounds, res.draft_ms);
        }
        std::printf(" | stop=%s\n", res.stop_reason.c_str());
        return 0;
    }

    if (cmd == "serve") {
        if (!rc.server.sys_cache_file.empty()) {
            std::ifstream wifs(rc.server.sys_cache_file, std::ios::binary);
            if (wifs) {
                std::string wsys((std::istreambuf_iterator<char>(wifs)), std::istreambuf_iterator<char>());
                if (wsys.size() >= 64) {
                    int wtok = 0;
                    double wms = 0.0;
                    std::string werr;
                    if (engine.warmup_system_prompt(wsys, wtok, wms, werr) && wtok > 0) {
                        std::printf("[obsidian] Auto-warmed system prompt cache (%d tokens in %.1f ms, %.1f tok/s) from %s\n",
                                    wtok, wms, (wms > 0.0 ? (wtok * 1000.0 / wms) : 0.0), rc.server.sys_cache_file.c_str());
                        std::fflush(stdout);
                    }
                }
            }
        }
        if (engine.audio_active()) {
            std::vector<float> dummy_pcm(4000, 0.0f);
            obsidian::EncodedImage dummy_enc;
            double ams = 0.0;
            std::string aerr;
            if (engine.encode_audio(dummy_pcm, 0, dummy_enc, ams, aerr)) {
                std::printf("[obsidian] Auto-warmed native audio GPU encoder (%.1f ms)\n", ams);
                std::fflush(stdout);
            }
        }
        if (!run_http_server(engine, rc.server, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    print_usage();
    return 1;
}
