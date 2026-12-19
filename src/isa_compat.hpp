#pragma once
// Bit-exact AVX2 fallbacks for AVX-VNNI and GFNI intrinsics.
//
// Force-included (-include isa_compat.hpp) when building with -DDEE_NO_VNNI=ON so the
// engine runs on AVX2 + FMA + F16C + BMI2 CPUs that lack AVX-VNNI / GFNI
// (e.g. Intel Skylake..Comet Lake, AMD Zen 1-3). On CPUs that have the real
// instructions this header is a no-op, so the default Gracemont build is unchanged.
//
// Expect lower throughput: vpdpbusd becomes ~8 AVX2 ops, and GFNI affine is scalar.

#include <immintrin.h>
#include <cstdint>

#if !defined(__AVXVNNI__) && !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
// vpdpbusd: acc.i32[k] += sum_{j<4} u8(a.byte[4k+j]) * s8(b.byte[4k+j]), wrapping, no saturation.
// _mm256_maddubs_epi16 is NOT a valid substitute (it saturates to int16), so widen to 16-bit
// and use _mm256_madd_epi16, which is exact for u8*s8 pair sums.
static inline __m256i dee_compat_dpbusd_epi32(__m256i acc, __m256i a_u8, __m256i b_s8) {
    const __m256i lo_mask = _mm256_set1_epi16(0x00FF);
    const __m256i a_even = _mm256_and_si256(a_u8, lo_mask);                    // zero-extend bytes 0,2
    const __m256i a_odd  = _mm256_srli_epi16(a_u8, 8);                          // zero-extend bytes 1,3
    const __m256i b_even = _mm256_srai_epi16(_mm256_slli_epi16(b_s8, 8), 8);    // sign-extend bytes 0,2
    const __m256i b_odd  = _mm256_srai_epi16(b_s8, 8);                          // sign-extend bytes 1,3
    const __m256i s_even = _mm256_madd_epi16(a_even, b_even);                   // a0*b0 + a2*b2
    const __m256i s_odd  = _mm256_madd_epi16(a_odd, b_odd);                     // a1*b1 + a3*b3
    return _mm256_add_epi32(acc, _mm256_add_epi32(s_even, s_odd));
}
#ifdef _mm256_dpbusd_epi32
#undef _mm256_dpbusd_epi32
#endif
#define _mm256_dpbusd_epi32(acc, a, b) dee_compat_dpbusd_epi32((acc), (a), (b))
#endif

#if !defined(__GFNI__)
// vgf2p8affineqb: for each byte x in qword q, result bit i =
//   parity(A.qword[q].byte[7 - i] & x) ^ imm8.bit[i]
static inline __m256i dee_compat_gf2p8affine_epi64_epi8(__m256i x, __m256i A, int imm8) {
    alignas(32) uint8_t xs[32];
    alignas(32) uint64_t as[4];
    alignas(32) uint8_t out[32];
    _mm256_store_si256(reinterpret_cast<__m256i *>(xs), x);
    _mm256_store_si256(reinterpret_cast<__m256i *>(as), A);
    for (int q = 0; q < 4; ++q) {
        const uint64_t m = as[q];
        for (int j = 0; j < 8; ++j) {
            const uint8_t v = xs[q * 8 + j];
            uint8_t r = 0;
            for (int i = 0; i < 8; ++i) {
                const uint8_t row = static_cast<uint8_t>(m >> (8 * (7 - i)));
                r |= static_cast<uint8_t>((__builtin_parity(static_cast<unsigned>(row & v)) & 1u) << i);
            }
            out[q * 8 + j] = static_cast<uint8_t>(r ^ static_cast<uint8_t>(imm8));
        }
    }
    return _mm256_load_si256(reinterpret_cast<const __m256i *>(out));
}
#ifdef _mm256_gf2p8affine_epi64_epi8
#undef _mm256_gf2p8affine_epi64_epi8
#endif
#define _mm256_gf2p8affine_epi64_epi8(x, A, imm) dee_compat_gf2p8affine_epi64_epi8((x), (A), (imm))
#endif
