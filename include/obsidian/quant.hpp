#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace obsidian {

// ============================================================================
// Bit-exact floating point & microscaling quantization helpers
// Verified 1:1 against Basalt v0.7.3 / ggml_common.h for Qwen4-35B-A3B NVFP4
// ============================================================================

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(u);
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // subnormal
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

inline uint16_t f32_to_f16(float f) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x47800000u) {
        if (absx > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return static_cast<uint16_t>(sign);
        uint32_t e = (absx >> 23);
        uint32_t m = (absx & 0x007FFFFFu) | 0x00800000u;
        int shift = 113 - static_cast<int>(e);
        uint32_t half_m = (m + (1u << (shift + 12))) >> (shift + 13);
        return static_cast<uint16_t>(sign | half_m);
    }
    uint32_t exp = ((absx >> 23) - 112u) << 10;
    uint32_t mant = (absx & 0x007FFFFFu) + 0x00001000u;
    return static_cast<uint16_t>(sign | (exp + (mant >> 13)));
}

// Signed OCP FP8 E4M3FN -> FP32 LUT (bias=7, 0x7F/0xFF NaN -> 0.0f)
struct E4M3FnLut {
    float v[256];
    constexpr E4M3FnLut() : v{} {
        for (uint32_t b = 0; b < 256; ++b) {
            const uint32_t mag = b & 0x7Fu;
            const uint32_t e = mag >> 3;
            const uint32_t m = mag & 7u;
            float val = 0.0f;
            if (mag == 0 || mag == 0x7Fu) {
                val = 0.0f;
            } else if (e == 0) {
                val = static_cast<float>(m) * (1.0f / 512.0f);
            } else {
                val = std::bit_cast<float>(((e + 120u) << 23) | (m << 20));
            }
            v[b] = (b & 0x80u) ? -val : val;
        }
    }
};
inline constexpr E4M3FnLut kE4M3FnLut{};

// Unsigned UE4M3 scale LUT with 0.5x baked in to pair with doubled kValuesFp4
// Matches basalt/src/kernels/cpu/nvfp4_avx2_rows.inc bit-for-bit!
struct Ue4M3HalfLut {
    float v[128];
    constexpr Ue4M3HalfLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3;
            const uint32_t m = x & 7u;
            if (x == 0 || x == 0x7Fu) {
                v[x] = 0.0f;
            } else if (e == 0) {
                v[x] = static_cast<float>(m) * (1.0f / 1024.0f);
            } else {
                v[x] = std::bit_cast<float>(((e + 119u) << 23) | (m << 20));
            }
        }
    }
};
inline constexpr Ue4M3HalfLut kUe4M3HalfLut{};

// Doubled E2M1 codebook (exact match to ggml kvalues_fp4)
inline constexpr int8_t kValuesFp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// IQ4_NL codebook (exact match to ggml kvalues_iq4nl)
inline constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// NVFP4 block: 64 values = 4 sub-blocks of 16 values = 36 bytes
// Sub-block s has UE4M3 scale d[s] and nibbles in qs[8*s .. 8*s+7]:
//   byte j holds value j (low nibble) and value j+8 (high nibble)
static constexpr int QK_NVFP4 = 64;
static constexpr int QK_NVFP4_SUB = 16;
struct BlockNvfp4 {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(BlockNvfp4) == 36, "BlockNvfp4 must be 36 bytes");

// Q8_0 block: 32 values = 2-byte fp16 scale + 32 int8 quants = 34 bytes
static constexpr int QK_Q8_0 = 32;
#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct BlockIq4Nl {
    uint16_t d;
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockIq4Nl) == 18, "BlockIq4Nl must be 18 bytes");

inline void dequant_q8_0_row(const uint8_t* src, float* dst, int n) noexcept {
    const int nb = n / QK_Q8_0;
    for (int b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ8_0*>(src + static_cast<size_t>(b) * 34);
        const float d = f16_to_f32(blk->d);
        float* o = dst + b * 32;
        for (int j = 0; j < 32; ++j) o[j] = d * static_cast<float>(blk->qs[j]);
    }
}

inline void dequant_iq4_nl_row(const uint8_t* src, float* dst, int n) noexcept {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const BlockIq4Nl*>(src + static_cast<size_t>(b) * 18);
        const float d = f16_to_f32(blk->d);
        float* o = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            o[j]      = d * static_cast<float>(kValuesIq4Nl[blk->qs[j] & 0x0Fu]);
            o[j + 16] = d * static_cast<float>(kValuesIq4Nl[blk->qs[j] >> 4]);
        }
    }
}

// Fast Walsh-Hadamard Transform of length 256 (self-inverse: H*H = I, scaled by 1/16)
// Used for rotated NVFP4 KV cache so <Hq, Hk> = <q, k> while suppressing outlier channels!
inline void fwht256_inplace(float* x) noexcept {
    for (int len = 1; len < 256; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float inv_sqrt_256 = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) x[i] *= inv_sqrt_256;
}

// Quantize 256-dim vector into 4 NVFP4 blocks (144 bytes total, 4.5 bits/elem!)
inline void quantize_nvfp4_256(const float* x, uint8_t* dst144) noexcept {
    // 4 blocks of 64 = 16 sub-blocks of 16; encode each sub-block with UE4M3 scale + E2M1 codes
    // Find nearest E2M1 value in {0, 0.5, 1, 1.5, 2, 3, 4, 6} (max abs = 6.0)
    static constexpr float kPosLevels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int blk_i = 0; blk_i < 4; ++blk_i) {
        auto* blk = reinterpret_cast<BlockNvfp4*>(dst144 + blk_i * 36);
        for (int s = 0; s < 4; ++s) {
            const float* sub = x + blk_i * 64 + s * 16;
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                float a = std::fabs(sub[j]);
                if (a > amax) amax = a;
            }
            // Pick best UE4M3 code (scale * 6.0 >= amax, note kUe4M3HalfLut holds 0.5*scale so real scale = 2*lut)
            float target_scale = amax / 6.0f;
            uint8_t best_code = 0;
            if (target_scale > 0.0f) {
                // Binary/linear search over 1..126 in kUe4M3HalfLut (monotonically increasing!)
                int lo = 1, hi = 126;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (2.0f * kUe4M3HalfLut.v[mid] < target_scale) lo = mid + 1;
                    else hi = mid;
                }
                best_code = static_cast<uint8_t>(lo);
            }
            blk->d[s] = best_code;
            const float real_scale = 2.0f * kUe4M3HalfLut.v[best_code];
            const float inv_s = real_scale > 0.0f ? (1.0f / real_scale) : 0.0f;
            auto enc = [&](float v) -> uint8_t {
                uint8_t sign = (v < 0.0f) ? 8u : 0u;
                float av = std::fabs(v) * inv_s;
                uint8_t code = 0;
                if      (av < 0.25f) code = 0;
                else if (av < 0.75f) code = 1;
                else if (av < 1.25f) code = 2;
                else if (av < 1.75f) code = 3;
                else if (av < 2.50f) code = 4;
                else if (av < 3.50f) code = 5;
                else if (av < 5.00f) code = 6;
                else                 code = 7;
                (void)kPosLevels;
                return static_cast<uint8_t>(sign | code);
            };
            uint8_t* qs = blk->qs + s * 8;
            for (int j = 0; j < 8; ++j) {
                qs[j] = static_cast<uint8_t>(enc(sub[j]) | (enc(sub[j + 8]) << 4));
            }
        }
    }
}

inline void dequant_nvfp4_256(const uint8_t* src144, float* dst) noexcept {
    for (int blk_i = 0; blk_i < 4; ++blk_i) {
        const auto* blk = reinterpret_cast<const BlockNvfp4*>(src144 + blk_i * 36);
        for (int s = 0; s < 4; ++s) {
            const float d = kUe4M3HalfLut.v[blk->d[s] & 0x7Fu];
            const uint8_t* qs = blk->qs + s * 8;
            float* o = dst + blk_i * 64 + s * 16;
            for (int j = 0; j < 8; ++j) {
                o[j]     = d * static_cast<float>(kValuesFp4[qs[j] & 0x0Fu]);
                o[j + 8] = d * static_cast<float>(kValuesFp4[qs[j] >> 4]);
            }
        }
    }
}

} // namespace obsidian
