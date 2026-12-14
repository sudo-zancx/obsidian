#include "obsidian/engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace obsidian;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("Usage: obsidian-bench <model.basalt> [--pp 128] [--tg 32] [--kv nvfp4|fp16] [--profile 36g|48g] [--dflash2|--no-dflash2] [--cpu] [--threads N]\n");
        return 1;
    }

    const std::string model_path = argv[1];
    int pp_len = 64;
    int tg_len = 32;
    MemProfile profile = MemProfile::AUTO;
    KvFormat kv_fmt = KvFormat::NVFP4;
    bool use_dflash2 = true;
    bool force_cpu = false;
    int cpu_threads = 0;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pp" && i + 1 < argc) pp_len = std::atoi(argv[++i]);
        else if (a == "--tg" && i + 1 < argc) tg_len = std::atoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) {
            const std::string k = argv[++i];
            kv_fmt = (k == "fp16") ? KvFormat::FP16 : (k == "int8" ? KvFormat::INT8 : KvFormat::NVFP4);
        } else if (a == "--profile" && i + 1 < argc) {
            const std::string p = argv[++i];
            profile = (p == "36g") ? MemProfile::M5_36GB : (p == "48g" ? MemProfile::M5_48GB : MemProfile::AUTO);
        } else if (a == "--dflash2") use_dflash2 = true;
        else if (a == "--no-dflash2") use_dflash2 = false;
        else if (a == "--cpu") force_cpu = true;
        else if (a == "--threads" && i + 1 < argc) cpu_threads = std::atoi(argv[++i]);
    }

    ObsidianEngine engine;
    std::string err;
    if (!engine.init(model_path, profile, std::max(4096, pp_len + tg_len + 64), kv_fmt, force_cpu, cpu_threads, err, use_dflash2)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    // Build deterministic synthetic prompt of pp_len tokens
    std::string seed_text = "Write a concise technical explanation of unified memory bandwidth, NVFP4 quantization, and sparse attention on modern GPUs. ";
    while (seed_text.size() < static_cast<size_t>(pp_len) * 8) seed_text += seed_text;
    auto ids = engine.tokenizer().encode(seed_text, true);
    if (static_cast<int>(ids.size()) > pp_len) ids.resize(static_cast<size_t>(pp_len));

    SamplingParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.max_tokens = tg_len;

    GenerateResult res;
    if (!engine.generate(ids, sp, nullptr, res, err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    const double pps = res.prefill_ms > 0.0 ? (res.prompt_tokens * 1000.0 / res.prefill_ms) : 0.0;
    const double tps = res.decode_ms  > 0.0 ? (res.generated_tokens * 1000.0 / res.decode_ms) : 0.0;

    std::printf("============================================================\n");
    std::printf("Obsidian Benchmark Summary\n");
    std::printf("  Backend:       %s\n", engine.backend().name().c_str());
    std::printf("  Plan:          %s\n", engine.plan().summary().c_str());
    std::printf("  DFlash2:       %s\n", engine.dflash2_active() ? "ON (block-8)" : "OFF");
    std::printf("  Prefill (pp%d): %.2f tok/s  (%.1f ms)\n", res.prompt_tokens, pps, res.prefill_ms);
    std::printf("  Decode  (tg%d): %.2f tok/s  (%.1f ms)\n", res.generated_tokens, tps, res.decode_ms);
    if (res.spec_rounds > 0) {
        std::printf("  Speculative:   %.2f accepted tok/round (%d rounds, draft=%.1f ms)\n",
                    res.spec_avg_accepted, res.spec_rounds, res.draft_ms);
    }
    const uint64_t ple_h = engine.model().ple_reader().hits();
    const uint64_t ple_m = engine.model().ple_reader().misses();
    const double ple_hr = (ple_h + ple_m) > 0 ? (100.0 * static_cast<double>(ple_h) / static_cast<double>(ple_h + ple_m)) : 0.0;
    std::printf("  PLE Cache Hit: %.1f%% (%llu hits / %llu misses)\n",
                ple_hr,
                static_cast<unsigned long long>(ple_h),
                static_cast<unsigned long long>(ple_m));
    std::printf("============================================================\n");
    return 0;
}
