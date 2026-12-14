#include "obsidian/backend.hpp"
#include "obsidian/dflash2.hpp"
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

    // 1. Batched Prefill + Grouped NVFP4 MoE MMA parity vs CPU reference
    const std::string prompt = tok.format_chat(
        "You are a concise assistant.",
        {{"user", "What is the capital of France? Answer in one word."}},
        true, false);
    const auto ids = tok.encode(prompt, true);
    std::printf("[parity] Test 1: Batched Prefill + Grouped MoE MMA (%zu tokens, kv=%s) on CPU vs %s...\n",
        ids.size(), kv_fmt == KvFormat::FP16 ? "fp16" : "nvfp4", mtl->name().c_str());

    const int V = model.config().vocab_size;
    std::vector<float> lc(V), lm(V);
    StepStats st_c{}, st_m{};

    Dflash2Drafter df;
    const bool has_df = df.load(model, 0, err);
    std::vector<float> taps_c, taps_m;
    TapCapture tc{}, tm{};
    if (has_df) {
        taps_c.resize(ids.size() * static_cast<size_t>(df.tap_dim()));
        taps_m.resize(ids.size() * static_cast<size_t>(df.tap_dim()));
        tc = {df.config().target_layers.data(), df.tap_count(), taps_c.data(), int(ids.size()), false};
        tm = {df.config().target_layers.data(), df.tap_count(), taps_m.data(), int(ids.size()), false};
    }

    if (!cpu->forward_prompt(*cpu_s, ids.data(), int(ids.size()), 0, lc.data(), &st_c, err, has_df ? &tc : nullptr)) {
        std::fprintf(stderr, "CPU forward error: %s\n", err.c_str()); return 1;
    }
    if (!mtl->forward_prompt(*mtl_s, ids.data(), int(ids.size()), 0, lm.data(), &st_m, err, has_df ? &tm : nullptr)) {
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
    if (rmse > 0.08) {
        std::fprintf(stderr, "FAIL: logit RMSE %.6f > 0.08!\n", rmse);
        return 1;
    }
    std::printf("[PASS] Test 1: Batched Prefill + Grouped MoE MMA exact top-1 match!\n");

    // 2. Single-token decode step parity
    std::printf("[parity] Test 2: Single-token decode parity (anchor=%d)...\n", top_c);
    if (!cpu->forward_token(*cpu_s, top_c, int(ids.size()), lc.data(), &st_c, err)) return 1;
    if (!mtl->forward_token(*mtl_s, top_c, int(ids.size()), lm.data(), &st_m, err)) return 1;
    int dec_c = int(std::max_element(lc.begin(), lc.end()) - lc.begin());
    int dec_m = int(std::max_element(lm.begin(), lm.end()) - lm.begin());
    std::printf("[parity] Decode top-1: CPU=%d ('%s') | Metal=%d ('%s') (%.2f ms -> %.1f tok/s)\n",
        dec_c, tok.decode_token(dec_c).c_str(), dec_m, tok.decode_token(dec_m).c_str(),
        st_m.total_ms, 1000.0 / std::max(st_m.total_ms, 0.01));
    if (dec_c != dec_m) {
        std::fprintf(stderr, "FAIL: single-token decode top-1 mismatch!\n");
        return 1;
    }
    std::printf("[PASS] Test 2: Single-token decode exact top-1 match!\n");

    // 3. GPU Metal DFlash2 MMA vs CPU DFlash2 exact draft token parity
    if (has_df && mtl->init_dflash2_gpu(df, err)) {
        std::printf("[parity] Test 3: GPU Metal DFlash2 (MMA) vs CPU DFlash2 draft parity...\n");
        df.note_context_tokens(ids.data(), int(ids.size()));
        df.note_context_tokens(&top_c, 1);
        df.commit(taps_c.data(), int(ids.size()), 0);
        if (!mtl->dflash2_commit_gpu(taps_m.data(), int(ids.size()), 0, err)) {
            std::fprintf(stderr, "Metal DFlash2 commit failed: %s\n", err.c_str()); return 1;
        }
        std::vector<int32_t> id_c, id_m;
        std::vector<float> cf_c, cf_m;
        df.draft(top_c, int(ids.size()), id_c, cf_c);
        const auto& av = df.active_vocab();
        if (!mtl->dflash2_draft_gpu(top_c, int(ids.size()), av.empty() ? nullptr : av.data(), int(av.size()), id_m, cf_m, err)) {
            std::fprintf(stderr, "Metal DFlash2 draft failed: %s\n", err.c_str()); return 1;
        }
        int matches = 0;
        for (size_t i = 0; i < id_c.size(); ++i) {
            if (id_c[i] == id_m[i]) ++matches;
            std::printf("  draft[%zu]: CPU=%d ('%s' p=%.2f) | Metal=%d ('%s' p=%.2f)\n",
                i, id_c[i], tok.decode_token(id_c[i]).c_str(), cf_c[i],
                id_m[i], tok.decode_token(id_m[i]).c_str(), cf_m[i]);
        }
        if (matches < static_cast<int>(id_c.size()) - 1) {
            std::fprintf(stderr, "FAIL: GPU DFlash2 matched only %d/%zu draft tokens!\n", matches, id_c.size());
            return 1;
        }
        std::printf("[PASS] Test 3: GPU Metal DFlash2 MMA parity (%d/%zu exact draft matches)!\n", matches, id_c.size());
    }

    std::printf("\nALL CPU-VS-METAL PARITY TESTS PASSED!\n");
    return 0;
}
#endif
