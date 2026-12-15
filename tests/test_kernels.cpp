#include "obsidian/basalt_format.hpp"
#include "obsidian/config.hpp"
#include "obsidian/model.hpp"
#include "obsidian/quant.hpp"
#include "obsidian/server.hpp"
#include "obsidian/session_pool.hpp"
#include "obsidian/simd_dot.hpp"
#include "obsidian/vision.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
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

    // 5. Test JSON RunConfig parser (including slots)
    {
        const char* tmp_path = "obsidian_test_cfg.json";
        {
            std::ofstream ofs(tmp_path);
            ofs << "{\"model\":\"test.basalt\",\"profile\":\"36g\",\"kv\":\"nvfp4\",\"max_context\":524288,\"slots\":3,"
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
        CHECK(rc.slots == 3, "config slots");
        CHECK(rc.use_dflash2, "config dflash2");
        CHECK(rc.server.port == 9090, "config server port");
        std::printf("[PASS] JSON RunConfig loader\n");
    }

    // 6. Test AVX2 / NEON SIMD dot products vs exact scalar reference
    {
        constexpr int N = 256;
        float x[N];
        int8_t wi8[N];
        uint16_t wbf[N];
        for (int i = 0; i < N; ++i) {
            x[i] = std::sin(0.17f * i) * 2.5f;
            wi8[i] = static_cast<int8_t>((i * 37) % 251 - 125);
            wbf[i] = f32_to_bf16(std::cos(0.23f * i) * 1.7f);
        }
        float ref_i8 = 0.0f, ref_bf = 0.0f;
        for (int i = 0; i < N; ++i) {
            ref_i8 += static_cast<float>(wi8[i]) * x[i];
            ref_bf += bf16_to_f32(wbf[i]) * x[i];
        }
        CHECK(std::fabs(dot_i8_simd(wi8, x, N) - ref_i8) < 1e-2f, "SIMD INT8 dot parity");
        CHECK(std::fabs(dot_bf16_simd(wbf, x, N) - ref_bf) < 1e-3f, "SIMD BF16 dot parity");

        BlockNvfp4 nvb[4];
        for (int b = 0; b < 4; ++b) {
            for (int s = 0; s < 4; ++s) nvb[b].d[s] = static_cast<uint8_t>(0x30 + b * 4 + s);
            for (int j = 0; j < 32; ++j) nvb[b].qs[j] = static_cast<uint8_t>((b * 31 + j * 19) & 0xFF);
        }
        float ref_nv = 0.0f;
        for (int b = 0; b < 4; ++b) {
            for (int s = 0; s < 4; ++s) {
                float d = kUe4M3HalfLut.v[nvb[b].d[s]];
                float sub = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = nvb[b].qs[s * 8 + j];
                    sub += kValuesFp4[byte & 0x0Fu] * x[b * 64 + s * 16 + j];
                    sub += kValuesFp4[byte >> 4]    * x[b * 64 + s * 16 + j + 8];
                }
                ref_nv += d * sub;
            }
        }
        const float got_nv = dot_nvfp4_simd(reinterpret_cast<const uint8_t*>(nvb), x, N);
        CHECK(std::fabs(got_nv - ref_nv) < 1e-2f, "SIMD NVFP4 dot parity");

        BlockQ8_0 q8b[8];
        for (int b = 0; b < 8; ++b) {
            q8b[b].d = f32_to_f16(0.05f * (b + 1));
            for (int j = 0; j < 32; ++j) q8b[b].qs[j] = static_cast<int8_t>((b * 13 + j * 7) % 200 - 100);
        }
        float ref_q8 = 0.0f;
        for (int b = 0; b < 8; ++b) {
            float d = f16_to_f32(q8b[b].d);
            for (int j = 0; j < 32; ++j) ref_q8 += d * q8b[b].qs[j] * x[b * 32 + j];
        }
        CHECK(std::fabs(dot_q8_0_simd(reinterpret_cast<const uint8_t*>(q8b), x, N) - ref_q8) < 1e-2f, "SIMD Q8_0 dot parity");
#if defined(OBSIDIAN_SIMD_AVX2)
        std::printf("[PASS] SIMD AVX2+FMA fast paths (INT8, BF16, NVFP4, Q8_0)\n");
#elif defined(OBSIDIAN_SIMD_NEON)
        std::printf("[PASS] SIMD ARM64 NEON fast paths (INT8, BF16, NVFP4, Q8_0)\n");
#else
        std::printf("[PASS] Scalar SIMD-compat paths (INT8, BF16, NVFP4, Q8_0)\n");
#endif
    }

    // 7. Test Multi-Slot SessionPool longest-prefix match & LRU eviction
    {
        std::vector<std::vector<int32_t>> slots = {
            {1, 2, 3, 4},
            {1, 2, 3, 4, 5, 6},
            {9, 9, 9}
        };
        std::vector<uint64_t> lru = {10, 20, 5};
        auto m1 = select_best_slot(slots, lru, {1, 2, 3, 4, 5, 6, 7, 8});
        CHECK(m1.slot_id == 1 && m1.matched_prefix == 6 && !m1.needed_reset, "longest prefix match picks slot 1");
        auto m2 = select_best_slot(slots, lru, {42, 43, 44});
        CHECK(m2.slot_id == 2 && m2.matched_prefix == 0 && m2.needed_reset, "miss evicts LRU slot 2");
        slots[2].clear();
        auto m3 = select_best_slot(slots, lru, {42, 43, 44});
        CHECK(m3.slot_id == 2 && m3.matched_prefix == 0 && !m3.needed_reset, "empty slot reused without reset");
        std::printf("[PASS] Multi-slot SessionPool longest-prefix + LRU\n");
    }

    // 8. Test Vision smart-resize, merge-order patch_pos, and bilinear axis_taps
    {
        int ow = 0, oh = 0;
        vision_smart_resize_dims(1920, 1080, 32, 1024, 589824, ow, oh);
        CHECK((ow % 32) == 0 && (oh % 32) == 0 && ow * oh <= 589824, "vision smart resize bounds");
        int py = 0, px = 0;
        vision_patch_pos(5, 8, py, px); // group 1 (gy=0, gx=1), r=1 -> py=0, px=3
        CHECK(py == 0 && px == 3, "vision merge-order patch_pos");
        int i0 = 0, i1 = 0;
        float d = 0.0f;
        vision_axis_taps(16, 15, i0, i1, d);
        CHECK(i0 == 47 && i1 == 47 && d == 0.0f, "vision align-corners axis_taps end");
        std::printf("[PASS] Vision smart-resize (%dx%d), merge-order patch_pos, bilinear taps\n", ow, oh);
    }

    // 9. Test 36GB vs 48GB Apple Silicon M5 Max memory planner
    {
        ModelConfig cfg;
        auto p36 = plan_memory_for_apple_silicon(cfg, MemProfile::M5_36GB, 524288, KvFormat::NVFP4);
        auto p48 = plan_memory_for_apple_silicon(cfg, MemProfile::M5_48GB, 1048576, KvFormat::NVFP4);
        CHECK(p36.experts_resident_gpu && !p36.ple_resident_ram && p36.estimated_wired_gib() < 26.0, "36GB M5 Max wired fit");
        CHECK(p48.experts_resident_gpu && p48.estimated_wired_gib() < 30.0, "48GB M5 Max wired fit");
        std::printf("[PASS] M5 Max 36GB plan: %s\n", p36.summary().c_str());
        std::printf("[PASS] M5 Max 48GB plan: %s\n", p48.summary().c_str());
    }

    // 10. Adversarial JSON parser fuzzing (depth bomb, truncated escapes, random garbage)
    {
        std::string deep(500, '[');
        deep.append(500, ']');
        JsonValue jv;
        std::string jerr;
        CHECK(!parse_json(deep, jv, jerr), "JSON depth bomb must fail cleanly");
        CHECK(jerr.find("depth") != std::string::npos, "JSON depth error message");

        const char* bad_inputs[] = {
            "", "{", "[", "{\"a\":", "\"unterminated", "\"\\u12\"", "\"\\x00\"",
            "[1,2,]", "{\"k\":true,}", "{\"a\":1 2}", "{\"a\":\"\\uD800\\uZZZZ\"}",
            "{\"k\":tru}", "{\"k\":fals}", "{\"k\":nul}", "}}}}"
        };
        for (const char* s : bad_inputs) {
            CHECK(!parse_json(s, jv, jerr), "malformed JSON must reject cleanly");
        }

        // Valid escaped unicode & nested payload
        CHECK(parse_json("{\"msg\":\"hi\\n\\u0041\\uD83D\\uDE80\",\"n\":-12.5e2,\"ok\":true}", jv, jerr), "valid unicode JSON");
        CHECK(jv.get("msg")->as_str().find("hi\nA") == 0, "unicode decode");

        // 500 deterministic random mutated inputs must never crash or trigger UB
        std::mt19937 rng(0xB051D1A4u);
        const char alphabet[] = "{}[],:\"-0123456789truefalsn\\u\t\n\r x";
        for (int it = 0; it < 500; ++it) {
            const int len = static_cast<int>(rng() % 96);
            std::string fuzz;
            fuzz.reserve(static_cast<size_t>(len));
            for (int j = 0; j < len; ++j) fuzz.push_back(alphabet[rng() % (sizeof(alphabet) - 1)]);
            JsonValue tmp;
            std::string terr;
            (void)parse_json(fuzz, tmp, terr);
        }
        std::printf("[PASS] Adversarial JSON fuzzing (depth-500 bomb + 515 malformed inputs)\n");
    }

    // 11. Adversarial HTTP header parser fuzzing
    {
        ParsedHttpHeader h;
        std::string herr;
        CHECK(parse_http_header_block(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8089\r\nContent-Length: 42\r\nContent-Type: application/json",
            h, herr), "valid HTTP header");
        CHECK(h.method == "POST" && h.path == "/v1/chat/completions" && h.has_content_length && h.content_length == 42, "parsed HTTP fields");

        const char* bad_hdrs[] = {
            "",
            "GARBAGE",
            "GET relative/path HTTP/1.1",
            "GET /health HTTP/2.0",
            "POST /v1/messages HTTP/1.1\r\nContent-Length: -5",
            "POST /v1/messages HTTP/1.1\r\nContent-Length: 12abc",
            "POST /v1/messages HTTP/1.1\r\nContent-Length: 99999999999999999999999999999",
            "POST /v1/messages HTTP/1.1\r\nBadHeaderNoColon",
            "POST /v1/messages HTTP/1.1\r\n:empty-key"
        };
        for (const char* bh : bad_hdrs) {
            CHECK(!parse_http_header_block(bh, h, herr), "malformed HTTP header must reject");
        }
        std::printf("[PASS] Adversarial HTTP header parser fuzzing (overflow, bad CL, bad version)\n");
    }

    // 12. Multi-slot SessionPool 10K-iteration stress + truncated .basalt guard
    {
        std::mt19937 rng(42);
        const int n_slots = 4;
        std::vector<std::vector<int32_t>> slots(static_cast<size_t>(n_slots));
        std::vector<uint64_t> lru(static_cast<size_t>(n_slots), 0);
        uint64_t seq = 0;
        for (int step = 0; step < 10000; ++step) {
            const int conv = static_cast<int>(rng() % 6);
            const int len = 4 + static_cast<int>(rng() % 24);
            std::vector<int32_t> prompt(static_cast<size_t>(len));
            prompt[0] = 1000 + conv;
            for (int j = 1; j < len; ++j) prompt[static_cast<size_t>(j)] = conv * 100 + j;

            SlotMatch m = select_best_slot(slots, lru, prompt);
            CHECK(m.slot_id >= 0 && m.slot_id < n_slots, "stress slot_id bounds");
            CHECK(m.matched_prefix < prompt.size(), "stress matched_prefix strictly < prompt len");
            if (!m.needed_reset && m.matched_prefix > 0) {
                CHECK(slots[static_cast<size_t>(m.slot_id)].size() == m.matched_prefix, "exact prefix cache hit");
                for (size_t j = 0; j < m.matched_prefix; ++j) {
                    CHECK(slots[static_cast<size_t>(m.slot_id)][j] == prompt[j], "prefix token equality");
                }
            }
            slots[static_cast<size_t>(m.slot_id)] = prompt;
            lru[static_cast<size_t>(m.slot_id)] = ++seq;
        }

        // Verify truncated / corrupt .basalt file fails cleanly without crash
        const std::string bad_path = "test_corrupt_basalt.tmp";
        {
            std::vector<uint8_t> fake(65536, 0);
            std::memcpy(fake.data(), "BASALTMF", 8);
            uint32_t ver = 2, cnt = 1;
            std::memcpy(fake.data() + 8, &ver, 4);
            std::memcpy(fake.data() + 12, &cnt, 4);
            std::memcpy(fake.data() + 64, "experts", 7);
            uint64_t off = 65536, sz = 1048576; // extends past EOF!
            std::memcpy(fake.data() + 64 + 64, &off, 8);
            std::memcpy(fake.data() + 64 + 72, &sz, 8);
            std::ofstream ofs(bad_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(fake.data()), static_cast<std::streamsize>(fake.size()));
        }
        BasaltFile bf;
        std::string berr;
        const bool opened = bf.open(bad_path, berr);
        std::remove(bad_path.c_str());
        CHECK(!opened && berr.find("EOF") != std::string::npos, "truncated .basalt section must reject cleanly");
        std::printf("[PASS] SessionPool 10K-iteration stress + truncated .basalt integrity guard\n");
    }

    std::printf("\nALL 12 KERNEL, SIMD, POOL, VISION, FUZZ & INTEGRITY TESTS PASSED!\n");
    return 0;
}
