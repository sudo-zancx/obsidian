#pragma once

#include "obsidian/quant.hpp"

#include <cstdint>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define OBSIDIAN_SIMD_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define OBSIDIAN_SIMD_NEON 1
#endif

namespace obsidian {

inline const char* simd_isa_name() noexcept {
#if defined(OBSIDIAN_SIMD_AVX2)
    return "AVX2+FMA";
#elif defined(OBSIDIAN_SIMD_NEON)
    return "ARM64 NEON";
#else
    return "Scalar";
#endif
}

// Vectorized FP32 x FP32 dot product (used by vision patch_embd projection)
inline float dot_f32_simd(const float* a, const float* b, int n) noexcept {
#if defined(OBSIDIAN_SIMD_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i + 0),  vld1q_f32(b + i + 0));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float acc = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

#if defined(OBSIDIAN_SIMD_AVX2)
inline float hsum256_ps(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

// Vectorized INT8 x FP32 dot product
inline float dot_i8_simd(const int8_t* w, const float* x, int n) noexcept {
#if defined(OBSIDIAN_SIMD_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8)));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    float acc = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) acc += static_cast<float>(w[i]) * x[i];
    return acc;
#elif defined(OBSIDIAN_SIMD_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        int8x16_t q8 = vld1q_s8(w + i);
        int16x8_t lo16 = vmovl_s8(vget_low_s8(q8));
        int16x8_t hi16 = vmovl_s8(vget_high_s8(q8));
        a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vld1q_f32(x + i + 0));
        a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(x + i + 12));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < n; ++i) acc += static_cast<float>(w[i]) * x[i];
    return acc;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += static_cast<float>(w[i + 0]) * x[i + 0];
        s1 += static_cast<float>(w[i + 1]) * x[i + 1];
        s2 += static_cast<float>(w[i + 2]) * x[i + 2];
        s3 += static_cast<float>(w[i + 3]) * x[i + 3];
    }
    float acc = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) acc += static_cast<float>(w[i]) * x[i];
    return acc;
#endif
}

// Vectorized BF16 x FP32 dot product
inline float dot_bf16_simd(const uint16_t* w, const float* x, int n) noexcept {
#if defined(OBSIDIAN_SIMD_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256i u0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i))), 16);
        __m256i u1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8))), 16);
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(u0), _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(u1), _mm256_loadu_ps(x + i + 8), acc1);
    }
    float acc = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) acc += bf16_to_f32(w[i]) * x[i];
    return acc;
#elif defined(OBSIDIAN_SIMD_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        uint16x8_t b = vld1q_u16(w + i);
        float32x4_t f0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(b)), 16));
        float32x4_t f1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(b)), 16));
        a0 = vfmaq_f32(a0, f0, vld1q_f32(x + i + 0));
        a1 = vfmaq_f32(a1, f1, vld1q_f32(x + i + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; ++i) acc += bf16_to_f32(w[i]) * x[i];
    return acc;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += bf16_to_f32(w[i + 0]) * x[i + 0];
        s1 += bf16_to_f32(w[i + 1]) * x[i + 1];
        s2 += bf16_to_f32(w[i + 2]) * x[i + 2];
        s3 += bf16_to_f32(w[i + 3]) * x[i + 3];
    }
    float acc = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) acc += bf16_to_f32(w[i]) * x[i];
    return acc;
#endif
}

// Vectorized NVFP4 (BlockNvfp4: 64 vals = 4 x 16 sub-blocks) x FP32 dot product
inline float dot_nvfp4_simd(const uint8_t* row_ptr, const float* x, int n) noexcept {
    const int nb = n / QK_NVFP4;
    const auto* blks = reinterpret_cast<const BlockNvfp4*>(row_ptr);
#if defined(OBSIDIAN_SIMD_AVX2)
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesFp4));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const BlockNvfp4& blk = blks[b];
        const float* xb = x + b * QK_NVFP4;
        for (int s = 0; s < 4; ++s) {
            const float d = kUe4M3HalfLut.v[blk.d[s]];
            __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + s * 8));
            __m128i lo_idx = _mm_and_si128(bytes, mask_lo);
            __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            __m128i lo_q = _mm_shuffle_epi8(lut, lo_idx);
            __m128i hi_q = _mm_shuffle_epi8(lut, hi_idx);
            __m256 f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_q));
            __m256 f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_q));
            const float* xs = xb + s * 16;
            __m256 prod = _mm256_fmadd_ps(f_lo, _mm256_loadu_ps(xs),
                          _mm256_mul_ps(f_hi, _mm256_loadu_ps(xs + 8)));
            total = _mm256_fmadd_ps(_mm256_set1_ps(d), prod, total);
        }
    }
    return hsum256_ps(total);
#elif defined(OBSIDIAN_SIMD_NEON)
    const int8x16_t lut = vld1q_s8(kValuesFp4);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    float32x4_t total = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const BlockNvfp4& blk = blks[b];
        const float* xb = x + b * QK_NVFP4;
        for (int s = 0; s < 4; ++s) {
            const float d = kUe4M3HalfLut.v[blk.d[s]];
            uint8x8_t raw8 = vld1_u8(blk.qs + s * 8);
            uint8x16_t bytes = vcombine_u8(raw8, raw8);
            uint8x16_t lo_idx = vandq_u8(bytes, mask_lo);
            uint8x16_t hi_idx = vshrq_n_u8(bytes, 4);
            int8x8_t lo_q = vget_low_s8(vqtbl1q_s8(lut, lo_idx));
            int8x8_t hi_q = vget_low_s8(vqtbl1q_s8(lut, hi_idx));
            int16x8_t lo16 = vmovl_s8(lo_q);
            int16x8_t hi16 = vmovl_s8(hi_q);
            const float* xs = xb + s * 16;
            float32x4_t p0 = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vld1q_f32(xs + 0)),
                                       vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(xs + 4));
            float32x4_t p1 = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vld1q_f32(xs + 8)),
                                       vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(xs + 12));
            total = vfmaq_f32(total, vdupq_n_f32(d), vaddq_f32(p0, p1));
        }
    }
    return vaddvq_f32(total);
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockNvfp4& blk = blks[b];
        const float* xb = x + b * QK_NVFP4;
        for (int s = 0; s < 4; ++s) {
            const float d = kUe4M3HalfLut.v[blk.d[s]];
            float sub = 0.0f;
            const uint8_t* q = blk.qs + s * 8;
            const float* xs = xb + s * 16;
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = q[j];
                sub += static_cast<float>(kValuesFp4[byte & 0x0Fu]) * xs[j];
                sub += static_cast<float>(kValuesFp4[byte >> 4])    * xs[j + 8];
            }
            acc += d * sub;
        }
    }
    return acc;
#endif
}

// Vectorized Q8_0 x FP32 dot product
inline float dot_q8_0_simd(const uint8_t* row_ptr, const float* x, int n) noexcept {
    const int nb = n / QK_Q8_0;
    const auto* blks = reinterpret_cast<const BlockQ8_0*>(row_ptr);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        acc += f16_to_f32(blks[b].d) * dot_i8_simd(blks[b].qs, x + b * QK_Q8_0, QK_Q8_0);
    }
    return acc;
}

} // namespace obsidian
