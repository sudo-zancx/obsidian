#include "obsidian/basalt_format.hpp"
#include "obsidian/config.hpp"
#include "obsidian/model.hpp"
#include "obsidian/quant.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using namespace obsidian;

#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); return 1; } \
} while (0)

int main() {
    // 1. Test BF16 / FP16 round-trip
    {
        float vals[] = {0.0f, 1.0f, -1.0f, 0.5f, -3.25f, 42.5f, 1e-3f};
        for (float v : vals) {
            float b = bf16_to_f32(f32_to_bf16(v));
            float h = f16_to_f32(f32_to_f16(v));
            CHECK(std::fabs(b - v) <= std::fabs(v) * 0.01f + 1e-6f, "bf16 roundtrip");
            CHECK(std::fabs(h - v) <= std::fabs(v) * 0.002f + 1e-6f, "f16 roundtrip");
        }
        std::printf("[PASS] BF16 / FP16 conversions\n");
    }

    // 2. Test UE4M3 half-scale LUT & E4M3FN LUT bit-exact properties
    {
        CHECK(kUe4M3HalfLut.v[0] == 0.0f, "UE4M3 zero");
        CHECK(kUe4M3HalfLut.v[0x7F] == 0.0f, "UE4M3 NaN -> 0");
        CHECK(std::fabs(kUe4M3HalfLut.v[7 << 3] - 0.5f) < 1e-7f, "UE4M3 1.0 half-scale");
        CHECK(std::fabs(kUe4M3HalfLut.v[1] - (1.0f / 1024.0f)) < 1e-9f, "UE4M3 min subnormal");
        CHECK(std::fabs(kE4M3FnLut.v[0x38] - 1.0f) < 1e-7f, "E4M3FN +1.0");
        CHECK(std::fabs(kE4M3FnLut.v[0xB8] + 1.0f) < 1e-7f, "E4M3FN -1.0");
        CHECK(std::fabs(kE4M3FnLut.v[0x7E] - 448.0f) < 1e-4f, "E4M3FN max 448.0");
        std::printf("[PASS] UE4M3 & E4M3FN LUTs\n");
    }

    // 3. Test FWHT-256 self-inverse + inner-product preservation (<Hq, Hk> == <q, k>)
    {
        float q[256], k[256], hq[256], hk[256];
        for (int i = 0; i < 256; ++i) {
            q[i] = std::sin(0.13f * i) * (i == 7 ? 25.0f : 1.0f);
            k[i] = std::cos(0.29f * i) * (i == 7 ? -18.0f : 1.0f);
            hq[i] = q[i]; hk[i] = k[i];
        }
        float dot_orig = 0.0f;
        for (int i = 0; i < 256; ++i) dot_orig += q[i] * k[i];
        fwht256_inplace(hq);
        fwht256_inplace(hk);
        float dot_rot = 0.0f;
        for (int i = 0; i < 256; ++i) dot_rot += hq[i] * hk[i];
        CHECK(std::fabs(dot_orig - dot_rot) < 1e-3f, "FWHT-256 inner product preservation");

        fwht256_inplace(hq);
        float max_err = 0.0f;
        for (int i = 0; i < 256; ++i) max_err = std::max(max_err, std::fabs(hq[i] - q[i]));
        CHECK(max_err < 1e-4f, "FWHT-256 self-inverse");

        float k_rot[256];
        std::memcpy(k_rot, k, sizeof(k));
        fwht256_inplace(k_rot);
        uint8_t packed[144];
        quantize_nvfp4_256(k_rot, packed);
        float k_dec[256];
        dequant_nvfp4_256(packed, k_dec);
        fwht256_inplace(k_dec);
        float dot_q = 0.0f;
        for (int i = 0; i < 256; ++i) dot_q += q[i] * k_dec[i];
        float rel_err = std::fabs(dot_q - dot_orig) / (std::fabs(dot_orig) + 1e-6f);
        CHECK(rel_err < 0.08f, "FWHT-256 + NVFP4 KV quantization dot accuracy");
        std::printf("[PASS] FWHT-256 + NVFP4 KV quantization (rel dot err=%.4f)\n", rel_err);
    }

    // 4. Test PLE n-gram hashing determinism & EOS cut boundary
    {
        PleConsts c{};
        c.mult[0] = 23703573157769ull;
        c.mult[1] = 20109073645365ull;
        c.mult[2] = 8052911324071ull;
        c.eos_token_id = 248044;
        for (int i = 0; i < 16; ++i) { c.vocab[i] = 10000019ull + i * 20; c.offset[i] = i * 10000000ull; }
        int32_t prev_neg[2] = {-1, -1};
        int32_t prev_eos[2] = {248044, 248044};
        uint32_t r1[16], r2[16];
        PleReader::compute_ngram_rows(42, prev_neg, c, r1);
        PleReader::compute_ngram_rows(42, prev_eos, c, r2);
        for (int i = 0; i < 16; ++i) CHECK(r1[i] == r2[i], "PLE EOS cut equivalence");
        std::printf("[PASS] PLE n-gram hash & EOS cut\n");
    }

    // 5. Test JSON RunConfig parser
    {
        const char* tmp_path = "obsidian_test_cfg.json";
        {
            std::ofstream ofs(tmp_path);
            ofs << "{\"model\":\"test.basalt\",\"profile\":\"36g\",\"kv\":\"nvfp4\",\"max_context\":524288,"
                << "\"dflash2\":true,\"server\":{\"host\":\"127.0.0.1\",\"port\":9090,\"served_model\":\"qwen4\"}}";
        }
        RunConfig rc;
        std::string cerr;
        CHECK(load_run_config_json(tmp_path, rc, cerr), "load_run_config_json");
        std::remove(tmp_path);
        CHECK(rc.model_path == "test.basalt", "config model");
        CHECK(rc.profile == MemProfile::M5_36GB, "config profile");
        CHECK(rc.kv_format == KvFormat::NVFP4, "config kv");
        CHECK(rc.max_ctx == 524288, "config max_ctx");
        CHECK(rc.use_dflash2, "config dflash2");
        CHECK(rc.server.port == 9090, "config server port");
        std::printf("[PASS] JSON RunConfig loader\n");
    }

    // 6. Test 36GB vs 48GB Apple Silicon M5 Max memory planner
    {
        ModelConfig cfg;
        auto p36 = plan_memory_for_apple_silicon(cfg, MemProfile::M5_36GB, 524288, KvFormat::NVFP4);
        auto p48 = plan_memory_for_apple_silicon(cfg, MemProfile::M5_48GB, 1048576, KvFormat::NVFP4);
        CHECK(p36.experts_resident_gpu && !p36.ple_resident_ram && p36.estimated_wired_gib() < 26.0, "36GB M5 Max wired fit");
        CHECK(p48.experts_resident_gpu && p48.estimated_wired_gib() < 30.0, "48GB M5 Max wired fit");
        std::printf("[PASS] M5 Max 36GB plan: %s\n", p36.summary().c_str());
        std::printf("[PASS] M5 Max 48GB plan: %s\n", p48.summary().c_str());
    }

    std::printf("\nALL KERNEL & PLANNER UNIT TESTS PASSED!\n");
    return 0;
}
