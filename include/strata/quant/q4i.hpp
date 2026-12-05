// include/strata/quant/q4i.hpp - Q4I (ggml type 99): Geode's "q4i" weights, stored in NVFP4's block.
//
// One block = 64 values = 4 sub-blocks of 16, the same 36 bytes and byte order as block_nvfp4:
//   d[4]   one E4M3FN scale byte per sub-block, the SIGN bit used (scales may be negative), 0x7F / 0xFF read as 0
//   qs[32] sub-block s = qs[8 s .. 8 s + 7]: value j (0..7) in the low nibble of qs[8 s + j], value j + 8 in its high nibble
// value = (code - 8) * e4m3(d[s]) * global, global = one FP32 per matrix (dense: per output row, see native_mmvq.hpp;
// routed experts: the blob tail {s_gate, s_up, s_down, 0} like NVFP4).  Unlike NVFP4 the level table is not doubled,
// so the scale is not halved.  Host and device (no tables: the level is code - 8, the scale is built from its bits).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q4I_HD __host__ __device__ __forceinline__
#else
#define STRATA_Q4I_HD inline
#endif

namespace strata::quant {

constexpr int kQ4iType = 99;        // GGML_TYPE_Q4I
constexpr int kQ4iBlock = 64;       // values a block
constexpr int kQ4iBlockBytes = 36;  // d[4] + qs[32]

STRATA_Q4I_HD uint32_t q4i_f2u(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u; std::memcpy(&u, &f, 4); return u;
#endif
}
STRATA_Q4I_HD float q4i_u2f(uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f; std::memcpy(&f, &u, 4); return f;
#endif
}

/// Signed E4M3FN (bias 7, 3 mantissa bits, no infinities) to FP32, exact; NaN (0x7F, 0xFF) and both zeros give +-0.
STRATA_Q4I_HD float q4i_e4m3_to_f32(uint8_t x) {
    const uint32_t m = x & 0x7Fu;
    if (m == 0u || m == 0x7Fu) return 0.0f;
    const uint32_t e = m >> 3, man = m & 7u;
    // subnormal: man * 2^-9; normal: (1 + man/8) * 2^(e-7) = FP32 exponent field e + 120, mantissa man << 20
    const float mag = e == 0u ? (float) man * 0.001953125f : q4i_u2f(((e + 120u) << 23) | (man << 20));
    return q4i_u2f(q4i_f2u(mag) | ((uint32_t) (x & 0x80u) << 24));
}

/// Four codes (bytes 0..15) to their levels code - 8 as int8 in the same byte lanes (no borrow between lanes).
STRATA_Q4I_HD int q4i_levels4(int codes) {
    return (int) ((((uint32_t) codes | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
}

/// FP32 to signed E4M3FN, round to nearest (ties away from zero on the mantissa bit, as ggml_fp32_to_ue4m3), clamped to
/// +-448; the reference quantizer's scale (Geode writes its own bytes, which the engine keeps as they are).
inline uint8_t q4i_f32_to_e4m3(float v) {
    const uint8_t sign = v < 0.0f ? 0x80 : 0x00;
    float x = v < 0.0f ? -v : v;
    if (!(x > 0.0f)) return 0;
    if (x > 448.0f) x = 448.0f;
    uint32_t bits; std::memcpy(&bits, &x, 4);
    const int fexp = (int) ((bits >> 23) & 0xFF) - 127;
    const int fman = (int) ((bits >> 20) & 0x7);
    int e = fexp + 7;
    if (e <= 0) {
        int man = (int) (x * 512.0f + 0.5f);
        if (man > 7) man = 7;   // (as ggml's ue4m3: the top of the subnormal range stays subnormal)
        if (man < 1) return 0;
        return (uint8_t) (sign | man);
    }
    if (e >= 15) return (uint8_t) (sign | 0x7E);
    int man = fman + (int) ((bits >> 19) & 1);
    if (man > 7) { man = 0; if (++e >= 15) return (uint8_t) (sign | 0x7E); }
    return (uint8_t) (sign | (e << 3) | man);
}

/// One 64-value block: the reference rounding (per 16 values d = the largest-magnitude value / -8 as signed E4M3, so that
/// value lands on code 0; code = clamp(round(x / d) + 8, 0, 15)).
inline void q4i_quantize_block(const float* x, uint8_t* out /* 36 bytes */) {
    for (int s = 0; s < 4; ++s) {
        const float* xb = x + 16 * s;
        float big = 0.0f;
        for (int j = 0; j < 16; ++j) if ((xb[j] < 0 ? -xb[j] : xb[j]) > (big < 0 ? -big : big)) big = xb[j];
        const uint8_t e = q4i_f32_to_e4m3(big / -8.0f);
        out[s] = e;
        const float d = q4i_e4m3_to_f32(e), id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < 8; ++j) {
            int c[2];
            for (int h = 0; h < 2; ++h) {
                const float q = xb[j + 8 * h] * id;
                int r = (int) (q < 0 ? q - 0.5f : q + 0.5f) + 8;
                c[h] = r < 0 ? 0 : r > 15 ? 15 : r;
            }
            out[4 + 8 * s + j] = (uint8_t) (c[0] | (c[1] << 4));
        }
    }
}

/// value i (0..63) of a block, without the global
inline float q4i_value(const uint8_t* blk, int i) {
    const int s = i / 16, j = i % 16;
    const uint8_t b = blk[4 + 8 * s + (j & 7)];
    const int code = j < 8 ? (b & 0xF) : (b >> 4);
    return (float) (code - 8) * q4i_e4m3_to_f32(blk[s]);
}

}  // namespace strata::quant
