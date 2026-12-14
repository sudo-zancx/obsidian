#include "obsidian/backend.hpp"
#include "obsidian/model.hpp"
#include "obsidian/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace obsidian;

#ifndef OBSIDIAN_HAS_METAL
int main() {
    std::printf("[SKIP] test_metal_parity requires Apple Silicon macOS with Metal.\n");
    return 0;
}
#else
int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: test_metal_parity <model.basalt> [fp16|nvfp4]\n");
        return 1;
    }
    const std::string path = argv[1];
    const KvFormat kv_fmt = (argc >= 3 && std::string(argv[2]) == "fp16") ? KvFormat::FP16 : KvFormat::NVFP4;

    ModelConfig dummy;
    MemoryPlan plan = plan_memory_for_apple_silicon(dummy, MemProfile::AUTO, 4096, kv_fmt);
    Qwen4Model model;
    std::string err;
    if (!model.load(path, plan, err)) {
        std::fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }
    BpeTokenizer tok;
    if (!tok.load_from_basalt(model.file(), err)) {
        std::fprintf(stderr, "Tokenizer failed: %s\n", err.c_str());
        return 1;
    }

    auto cpu = create_cpu_backend(0);
    auto mtl = create_metal_backend();
    if (!cpu->init(model, err)) { std::fprintf(stderr, "CPU init: %s\n", err.c_str()); return 1; }
    if (!mtl->init(model, err)) { std::fprintf(stderr, "Metal init: %s\n", err.c_str()); return 1; }

    auto cpu_s = cpu->create_session(4096, kv_fmt, err);
    auto mtl_s = mtl->create_session(4096, kv_fmt, err);

    const std::string prompt = tok.format_chat(
        "You are a concise assistant.",
        {{"user", "What is the capital of France? Answer in one word."}},
        true, false);
    const auto ids = tok.encode(prompt, true);
    std::printf("[parity] Testing %zu prompt tokens on CPU vs %s (kv=%s)...\n",
        ids.size(), mtl->name().c_str(), kv_fmt == KvFormat::FP16 ? "fp16" : "nvfp4");

    const int V = model.config().vocab_size;
    std::vector<float> lc(V), lm(V);
    StepStats st_c{}, st_m{};

    if (!cpu->forward_prompt(*cpu_s, ids.data(), int(ids.size()), 0, lc.data(), &st_c, err)) {
        std::fprintf(stderr, "CPU forward error: %s\n", err.c_str()); return 1;
    }
    if (!mtl->forward_prompt(*mtl_s, ids.data(), int(ids.size()), 0, lm.data(), &st_m, err)) {
        std::fprintf(stderr, "Metal forward error: %s\n", err.c_str()); return 1;
    }

    int top_c = int(std::max_element(lc.begin(), lc.end()) - lc.begin());
    int top_m = int(std::max_element(lm.begin(), lm.end()) - lm.begin());
    double max_abs = 0.0, sum_sq = 0.0;
    for (int i = 0; i < V; ++i) {
        double d = std::fabs(double(lc[i]) - double(lm[i]));
        if (d > max_abs) max_abs = d;
        sum_sq += d * d;
    }
    double rmse = std::sqrt(sum_sq / V);

    std::printf("[parity] CPU   top-1: id=%d ('%s') logit=%.4f (%.1f ms)\n",
        top_c, tok.decode_token(top_c).c_str(), lc[top_c], st_c.total_ms);
    std::printf("[parity] Metal top-1: id=%d ('%s') logit=%.4f (%.1f ms, %.1fx speedup)\n",
        top_m, tok.decode_token(top_m).c_str(), lm[top_m], st_m.total_ms, st_c.total_ms / std::max(st_m.total_ms, 0.01));
    std::printf("[parity] Logit diff across 248,320 vocab: max_abs=%.5f rmse=%.6f\n", max_abs, rmse);

    if (top_c != top_m) {
        std::fprintf(stderr, "FAIL: top-1 token mismatch between CPU and Metal!\n");
        return 1;
    }
    if (rmse > 0.05) {
        std::fprintf(stderr, "FAIL: logit RMSE %.6f > 0.05!\n", rmse);
        return 1;
    }
    std::printf("[PASS] CPU-vs-Metal EXACT TOP-1 MATCH & PARITY VERIFIED!\n");
    return 0;
}
#endif
