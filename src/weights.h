// GGUF weight formats -> the engine's row formats (CPU, load time).
//
// The engine keeps every matrix in one of a few row formats that the GPU reads in place during generation and
// expands to FP16 for prompt processing.  A row of K weights is [per-unit headers][codes], a unit being 32
// weights:
//   F_H    K halves
//   F_Q8   K/32 half scales, K int8                          w = s * q               (Q8_0: exact)
//   F_N4   K/32 x (half a, half b), K nibbles                w = a * n + b           (Q4_K, Q4_0: exact)
//   F_N4T  same layout                                       w = a * kvalues[n]      (IQ4_NL, IQ4_XS: exact)
//   F_N5   K/32 x (a, b), K/32 uints of high bits, K nibbles w = a * n + b, n < 32   (Q5_K: exact)
//   F_T2   K/64 half scales, K 2-bit codes                   w = s * (c - 1)         (Q2_0: exact)
//   F_Q8S  K/16 half scales, K int8                          w = s * q               (Q6_K, Q3_K, IQ3_S: exact)
// In a unit the nibble of weight j (j < 16) is the low half of byte j and weight 16 + j the high half.
// Every other supported GGUF format is dequantized and stored as F_Q8 (finer than any of them).
#pragma once
#include "gguf.h"
#include "quant_tables.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qw {

enum Fmt : int {
    F_H = 0, F_Q8 = 1, F_N4 = 2, F_N4T = 3, F_N5 = 4, F_T2 = 5, F_Q8S = 6,
    F_Q8T = 7, F_N4L = 8, F_N4TL = 9, F_N5L = 10, F_Q8ST = 11,
    F_Q4KT = 12, F_Q5KT = 13, F_Q6KT = 14,
    F_COUNT = 15
};

inline size_t fmt_row_bytes(int fmt, size_t K) {
    switch (fmt) {
        case F_H: return K * 2;
        case F_Q8: case F_Q8T: return K + K / 16;
        case F_N5: case F_N5L: return K / 2 + K / 4;
        case F_T2: return K / 4 + K / 32;
        case F_Q8S: case F_Q8ST: return K + K / 8;
        case F_N4TL: return K / 2 + K / 16;
        case F_Q4KT: return (K / 256) * 148;
        case F_Q5KT: return (K / 256) * 180;
        case F_Q6KT: return (K / 256) * 210;
        default: return K / 2 + K / 8;
    }
}

inline const char * fmt_name(int fmt) {
    static const char * n[] = {
        "fp16", "8-bit", "4-bit", "4-bit (codebook)", "5-bit", "2-bit", "8-bit (16-weight scales)",
        "8-bit (tiled)", "4-bit (tiled)", "4-bit codebook (tiled)", "5-bit (tiled)", "8-bit 16w (tiled)",
        "4-bit Q4_K (tiled)", "5-bit Q5_K (tiled)", "6-bit Q6_K (tiled)"
    };
    return n[fmt];
}

inline bool fmt_is_tiled(int fmt) {
    return fmt >= F_Q8T;
}

inline float half_at(const uint8_t * p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (float) h;
}

inline void put_half(uint8_t * p, float v) {
    const __fp16 h = (__fp16) v;
    memcpy(p, &h, 2);
}

// 6-bit scale / min number k of a K-quant super-block
inline void k4_scale_min(int k, const uint8_t * sc, uint8_t * s6, uint8_t * m6) {
    if (k < 4) { *s6 = sc[k] & 63; *m6 = sc[k + 4] & 63; }
    else { *s6 = (uint8_t) ((sc[k + 4] & 0xF) | ((sc[k - 4] >> 6) << 4)); *m6 = (uint8_t) ((sc[k + 4] >> 4) | ((sc[k] >> 6) << 4)); }
}

// the 16 6-bit scales of a Q3_K super-block
inline void q3k_scales(const uint8_t * p, int8_t * sc) {
    uint32_t aux[4];
    memcpy(aux, p, 12);
    const uint32_t tmp = aux[2], m1 = 0x03030303u, m2 = 0x0f0f0f0fu;
    aux[2] = ((aux[0] >> 4) & m2) | (((tmp >> 4) & m1) << 4);
    aux[3] = ((aux[1] >> 4) & m2) | (((tmp >> 6) & m1) << 4);
    aux[0] = (aux[0] & m2) | (((tmp >> 0) & m1) << 4);
    aux[1] = (aux[1] & m2) | (((tmp >> 2) & m1) << 4);
    memcpy(sc, aux, 16);
}

// the scales of the 16 groups of 16 weights of a super-block whose weights are small integers times them
inline void block_scales16(uint32_t type, const uint8_t * blk, float * s) {
    if (type == GG_Q6_K) {
        const float d = half_at(blk + 208);
        for (int g = 0; g < 16; ++g) s[g] = d * (float) (int8_t) blk[192 + g];
    } else if (type == GG_Q3_K) {
        int8_t sc[16];
        q3k_scales(blk + 96, sc);
        const float d = half_at(blk + 108);
        for (int g = 0; g < 16; ++g) s[g] = d * (float) (sc[g] - 32);
    } else {   // IQ3_S
        const float d = half_at(blk);
        for (int g = 0; g < 16; ++g) s[g] = d * (float) (1 + 2 * ((blk[106 + g / 4] >> (4 * ((g / 2) % 2))) & 0xF));
    }
}

inline bool dequant_supported(uint32_t type) {
    switch (type) {
        case GG_F32: case GG_F16: case GG_BF16: case GG_Q8_0: case GG_Q4_0: case GG_Q5_0: case GG_Q3_K: case GG_Q4_K: case GG_Q5_K:
        case GG_Q6_K: case GG_IQ4_NL: case GG_IQ4_XS: case GG_IQ3_S: case GG_Q2_0:
            return true;
        default: return false;
    }
}

// Elements [i0, i1) of a tensor's data -> f32; both bounds must be multiples of 256.
inline void dequant_range(uint32_t type, const uint8_t * src, size_t i0, size_t i1, float * y) {
    switch (type) {
        case GG_F32: memcpy(y, src + i0 * 4, (i1 - i0) * 4); break;
        case GG_F16: for (size_t i = i0; i < i1; ++i) *y++ = half_at(src + i * 2); break;
        case GG_BF16:
            for (size_t i = i0; i < i1; ++i) {
                uint16_t b; memcpy(&b, src + i * 2, 2);
                const uint32_t u = (uint32_t) b << 16;
                memcpy(y++, &u, 4);
            }
            break;
        case GG_Q8_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b) {
                const uint8_t * blk = src + b * 34;
                const float d = half_at(blk);
                const int8_t * q = (const int8_t *) (blk + 2);
                for (int k = 0; k < 32; ++k) *y++ = d * (float) q[k];
            }
            break;
        case GG_Q4_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 18;
                const float d = half_at(blk);
                for (int j = 0; j < 16; ++j) {
                    y[j] = (float) ((blk[2 + j] & 0x0F) - 8) * d;
                    y[j + 16] = (float) ((blk[2 + j] >> 4) - 8) * d;
                }
            }
            break;
        case GG_Q5_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 22;
                const float d = half_at(blk);
                uint32_t qh; memcpy(&qh, blk + 2, 4);
                const uint8_t * qs = blk + 6;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t h0 = (uint8_t) (((qh >> j) << 4) & 0x10), h1 = (uint8_t) ((qh >> (j + 12)) & 0x10);
                    y[j] = (float) (((qs[j] & 0x0F) | h0) - 16) * d;
                    y[j + 16] = (float) (((qs[j] >> 4) | h1) - 16) * d;
                }
            }
            break;
        case GG_Q2_0:   // {d, 16 bytes of 2-bit codes}: 00 = -1, 01 = 0, 10 = +1, 11 = +2
            for (size_t b = i0 / 64; b < i1 / 64; ++b) {
                const uint8_t * blk = src + b * 18;
                const float d = half_at(blk);
                for (int j = 0; j < 64; ++j) *y++ = (float) ((int) ((blk[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
            }
            break;
        case GG_Q3_K:   // {32 bytes high bits, 64 bytes low 2 bits, 12 bytes of 6-bit scales, d}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 110;
                const uint8_t * hm = blk, * q = blk + 32;
                const float d = half_at(blk + 108);
                int8_t sc[16];
                q3k_scales(blk + 96, sc);
                int is = 0;
                uint8_t m = 1;
                for (int n = 0; n < 256; n += 128, q += 32) {
                    for (int j = 0, shift = 0; j < 4; ++j, shift += 2, m = (uint8_t) (m << 1)) {
                        float dl = d * (float) (sc[is++] - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        dl = d * (float) (sc[is++] - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int) ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    }
                }
            }
            break;
        case GG_Q4_K:   // {d, dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 144;
                const float d = half_at(blk), mn = half_at(blk + 2);
                const uint8_t * sc = blk + 4, * q = blk + 16;
                for (int j = 0, is = 0; j < 4; ++j, is += 2, q += 32) {
                    uint8_t s6, m6;
                    k4_scale_min(is, sc, &s6, &m6);
                    const float d1 = d * s6, m1 = mn * m6;
                    k4_scale_min(is + 1, sc, &s6, &m6);
                    const float d2 = d * s6, m2 = mn * m6;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float) (q[l] >> 4) - m2;
                }
            }
            break;
        case GG_Q5_K:   // {d, dmin, 12 bytes of scales/mins, 32 bytes of high bits, 128 bytes of low nibbles}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 176;
                const float d = half_at(blk), mn = half_at(blk + 2);
                const uint8_t * sc = blk + 4, * qh = blk + 16, * ql = blk + 48;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0, is = 0; j < 4; ++j, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
                    uint8_t s6, m6;
                    k4_scale_min(is, sc, &s6, &m6);
                    const float d1 = d * s6, m1 = mn * m6;
                    k4_scale_min(is + 1, sc, &s6, &m6);
                    const float d2 = d * s6, m2 = mn * m6;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                }
            }
            break;
        case GG_Q6_K:   // {128 bytes low nibbles, 64 bytes high 2 bits, 16 int8 scales, d}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 210;
                const uint8_t * ql = blk, * qh = blk + 128;
                const int8_t * sc = (const int8_t *) (blk + 192);
                const float d = half_at(blk + 208);
                for (int n = 0; n < 256; n += 128, y += 128, ql += 64, qh += 32, sc += 8) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l] = d * (float) sc[is] * (float) q1;
                        y[l + 32] = d * (float) sc[is + 2] * (float) q2;
                        y[l + 64] = d * (float) sc[is + 4] * (float) q3;
                        y[l + 96] = d * (float) sc[is + 6] * (float) q4;
                    }
                }
            }
            break;
        case GG_IQ4_NL:   // {d, 16 nibble bytes}
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 18;
                const float d = half_at(blk);
                for (int j = 0; j < 16; ++j) {
                    y[j] = d * (float) qt::kvalues_iq4nl[blk[2 + j] & 0xF];
                    y[j + 16] = d * (float) qt::kvalues_iq4nl[blk[2 + j] >> 4];
                }
            }
            break;
        case GG_IQ4_XS:   // {d, 16 bits of scale high bits, 4 bytes of scale low nibbles, 128 nibble bytes}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 136;
                const float d = half_at(blk);
                uint16_t sh; memcpy(&sh, blk + 2, 2);
                const uint8_t * sl = blk + 4, * qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib, y += 32, qs += 16) {
                    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    const float dl = d * (float) (ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j] = dl * (float) qt::kvalues_iq4nl[qs[j] & 0xF];
                        y[j + 16] = dl * (float) qt::kvalues_iq4nl[qs[j] >> 4];
                    }
                }
            }
            break;
        case GG_IQ3_S:   // {d, 64 bytes grid indices, 8 bytes of index high bits, 32 bytes of signs, 4 bytes of scales}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 110;
                const float d = half_at(blk);
                const uint8_t * qs = blk + 2, * qh = blk + 66, * signs = blk + 74, * scales = blk + 106;
                for (int ib = 0; ib < 8; ++ib, qs += 8, signs += 4) {
                    const float db = d * (float) (1 + 2 * ((scales[ib / 2] >> (4 * (ib % 2))) & 0xF));
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = qt::iq3s_grid[qs[2 * l] | ((qh[ib] << (8 - 2 * l)) & 256)];
                        const uint32_t g2 = qt::iq3s_grid[qs[2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)];
                        for (int j = 0; j < 4; ++j) {
                            y[j] = db * (float) ((g1 >> (8 * j)) & 255) * ((signs[l] & (1 << j)) ? -1.0f : 1.0f);
                            y[j + 4] = db * (float) ((g2 >> (8 * j)) & 255) * ((signs[l] & (1 << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            break;
        default: throw std::runtime_error("engine: unsupported tensor type " + std::to_string(type));
    }
}

// the row format a GGUF tensor type is stored in
inline int native_fmt(uint32_t type, size_t K, bool force8) {
    if (!dequant_supported(type)) throw std::runtime_error("engine: unsupported GGUF tensor type " + std::to_string(type));
    if (type == GG_F32 || type == GG_F16 || type == GG_BF16) return F_H;
    if (force8) return F_Q8;
    switch (type) {
        case GG_Q4_K: case GG_Q4_0: return F_N4;
        case GG_Q5_K: return F_N5;
        case GG_IQ4_NL: case GG_IQ4_XS: return F_N4T;
        case GG_Q2_0: return K % 128 == 0 ? F_T2 : F_Q8;
        case GG_Q6_K: case GG_Q3_K: case GG_IQ3_S: return F_Q8S;
        default: return F_Q8;
    }
}

// 32 nibbles in "byte l = (weight l | weight l+16 << 4)" order from a K-quant half-block (32 bytes, one nibble each)
inline void pack_nibbles32(const uint8_t * q, int shift, uint8_t * o) {
    for (int l = 0; l < 16; ++l) o[l] = (uint8_t) (((q[l] >> shift) & 0xF) | (((q[l + 16] >> shift) & 0xF) << 4));
}

// a row of K f32 weights -> F_H, F_Q8, or F_N4
inline void encode_f32(const float * w, size_t K, int fmt, uint8_t * dst) {
    if (fmt == F_H) {
        for (size_t i = 0; i < K; ++i) put_half(dst + i * 2, w[i]);
        return;
    }
    const size_t nb = K / 32;
    if (fmt == F_N4) {
        uint8_t * hd = dst;
        uint8_t * qs = dst + nb * 4;
        for (size_t u = 0; u < nb; ++u) {
            const float * v = w + u * 32;
            float mn = v[0], mx = v[0];
            for (int k = 1; k < 32; ++k) { mn = std::min(mn, v[k]); mx = std::max(mx, v[k]); }
            const float sc = (mx - mn) / 15.0f;
            put_half(hd + u * 4, sc);
            put_half(hd + u * 4 + 2, mn);
            const float a = half_at(hd + u * 4), b = half_at(hd + u * 4 + 2);
            const float inv = a > 0 ? 1.0f / a : 0.0f;
            uint8_t * q = qs + u * 16;
            for (int l = 0; l < 16; ++l) {
                const int q0 = std::max(0, std::min(15, (int) lroundf((v[l] - b) * inv)));
                const int q1 = std::max(0, std::min(15, (int) lroundf((v[l + 16] - b) * inv)));
                q[l] = (uint8_t) (q0 | (q1 << 4));
            }
        }
        return;
    }
    for (size_t u = 0; u < nb; ++u) {
        const float * v = w + u * 32;
        float mx = 0;
        for (int k = 0; k < 32; ++k) mx = std::max(mx, fabsf(v[k]));
        put_half(dst + u * 2, mx / 127.0f);
        const float sc = half_at(dst + u * 2);
        const float inv = sc > 0 ? 1.0f / sc : 0.0f;
        int8_t * q = (int8_t *) (dst + nb * 2 + u * 32);
        for (int k = 0; k < 32; ++k) q[k] = (int8_t) std::max(-127.0f, std::min(127.0f, roundf(v[k] * inv)));
    }
}

// normalized Walsh-Hadamard transform (Sylvester order) of consecutive blocks of `bs` elements, in place
inline void fwht_blocks(float * x, size_t n, size_t bs) {
    const float sc = 1.0f / sqrtf((float) bs);
    for (size_t b0 = 0; b0 < n; b0 += bs) {
        float * v = x + b0;
        for (size_t h = 1; h < bs; h <<= 1)
            for (size_t i = 0; i < bs; i += h << 1)
                for (size_t j = i; j < i + h; ++j) {
                    const float p = v[j], q = v[j + h];
                    v[j] = p + q; v[j + h] = p - q;
                }
        for (size_t i = 0; i < bs; ++i) v[i] *= sc;
    }
}

// One row of K weights of tensor data `src` (row index r) -> the row format `fmt` at `dst`.  `tmp` holds K floats.
inline void encode_row(uint32_t type, const uint8_t * src, size_t r, size_t K, int fmt, uint8_t * dst, float * tmp) {
    const size_t nb = K / 32, e0 = r * K;
    if (fmt == F_H) {
        if (type == GG_F16) { memcpy(dst, src + e0 * 2, K * 2); return; }
        if (type == GG_BF16) {
            for (size_t i = 0; i < K; ++i) {
                uint16_t b; memcpy(&b, src + (e0 + i) * 2, 2);
                const uint32_t u = (uint32_t) b << 16;
                float f; memcpy(&f, &u, 4);
                put_half(dst + i * 2, f);
            }
            return;
        }
        dequant_range(type, src, e0, e0 + K, tmp);
        encode_f32(tmp, K, F_H, dst);
        return;
    }
    if (fmt == F_Q8) {
        if (type == GG_Q8_0) {
            const uint8_t * s = src + e0 / 32 * 34;
            for (size_t u = 0; u < nb; ++u) {
                memcpy(dst + u * 2, s + u * 34, 2);
                memcpy(dst + nb * 2 + u * 32, s + u * 34 + 2, 32);
            }
            return;
        }
        dequant_range(type, src, e0, e0 + K, tmp);
        encode_f32(tmp, K, F_Q8, dst);
        return;
    }
    if (fmt == F_Q8S) {     // integers times a scale per 16 weights
        dequant_range(type, src, e0, e0 + K, tmp);
        const size_t bsz = type == GG_Q6_K ? 210 : 110;
        for (size_t b = 0; b < K / 256; ++b) {
            float s[16];
            block_scales16(type, src + (e0 / 256 + b) * bsz, s);
            for (int g = 0; g < 16; ++g) {
                const size_t i0 = b * 256 + (size_t) g * 16;
                put_half(dst + i0 / 16 * 2, s[g]);
                int8_t * q = (int8_t *) (dst + nb * 4 + i0);
                for (int k = 0; k < 16; ++k) q[k] = s[g] != 0 ? (int8_t) std::max(-127L, std::min(127L, lroundf(tmp[i0 + k] / s[g]))) : 0;
            }
        }
        return;
    }
    if (fmt == F_T2) {      // Q2_0
        const uint8_t * s = src + e0 / 64 * 18;
        for (size_t u = 0; u < nb / 2; ++u) {
            memcpy(dst + u * 2, s + u * 18, 2);
            memcpy(dst + nb + u * 16, s + u * 18 + 2, 16);
        }
        return;
    }
    if (fmt == F_N4 && type != GG_Q4_K && type != GG_Q4_0) {
        dequant_range(type, src, e0, e0 + K, tmp);
        encode_f32(tmp, K, F_N4, dst);
        return;
    }
    uint8_t * hd = dst;                                            // (a, b) per unit
    uint8_t * qh = dst + nb * 4;                                   // F_N5 only
    uint8_t * qs = dst + nb * 4 + (fmt == F_N5 ? nb * 4 : 0);
    if (type == GG_IQ4_NL || type == GG_Q4_0) {
        const uint8_t * s = src + e0 / 32 * 18;
        for (size_t u = 0; u < nb; ++u) {
            memcpy(hd + u * 4, s + u * 18, 2);
            if (type == GG_Q4_0) put_half(hd + u * 4 + 2, -8.0f * half_at(s + u * 18));   // w = d * (n - 8)
            else memset(hd + u * 4 + 2, 0, 2);
            memcpy(qs + u * 16, s + u * 18 + 2, 16);
        }
        return;
    }
    for (size_t b = 0; b < K / 256; ++b) {
        const uint8_t * blk = src + (e0 / 256 + b) * (type == GG_Q4_K ? 144 : type == GG_Q5_K ? 176 : 136);
        const size_t u0 = b * 8;
        if (type == GG_IQ4_XS) {
            const float d = half_at(blk);
            uint16_t sh; memcpy(&sh, blk + 2, 2);
            const uint8_t * sl = blk + 4;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                put_half(hd + (u0 + ib) * 4, d * (float) (ls - 32));
                memset(hd + (u0 + ib) * 4 + 2, 0, 2);
            }
            memcpy(qs + u0 * 16, blk + 8, 128);
            continue;
        }
        const float d = half_at(blk), mn = half_at(blk + 2);
        const uint8_t * sc = blk + 4;
        const uint8_t * hb = blk + 16;                             // Q5_K high bits
        const uint8_t * ql = blk + (type == GG_Q5_K ? 48 : 16);
        for (int j = 0; j < 4; ++j) {
            for (int h = 0; h < 2; ++h) {
                const size_t u = u0 + j * 2 + h;
                uint8_t s6, m6;
                k4_scale_min(j * 2 + h, sc, &s6, &m6);
                put_half(hd + u * 4, d * (float) s6);
                put_half(hd + u * 4 + 2, -mn * (float) m6);
                pack_nibbles32(ql + j * 32, h * 4, qs + u * 16);
                if (fmt == F_N5) {
                    uint32_t bits = 0;
                    for (int l = 0; l < 32; ++l) bits |= (uint32_t) ((hb[l] >> (2 * j + h)) & 1) << l;
                    memcpy(qh + u * 4, &bits, 4);
                }
            }
        }
    }
}

// Pack a single untiled row `rowbuf` into row `r` of a tiled segment `dst` (tile height `T`, e.g. 64).
inline void pack_tiled_row(int fmt, const uint8_t * rowbuf, size_t r, size_t K, size_t T, uint8_t * dst) {
    const size_t nb = K / 32;
    const size_t tg = r / T, rl = r % T;
    if (fmt == F_Q8T) {
        uint8_t * base = dst + tg * (T * (K + K / 16));
        for (size_t u = 0; u < nb; ++u) {
            uint8_t * t = base + u * (T * 34);
            memcpy(t + rl * 2, rowbuf + u * 2, 2);
            memcpy(t + T * 2 + rl * 32, rowbuf + nb * 2 + u * 32, 32);
        }
    } else if (fmt == F_N4L) {
        uint8_t * base = dst + tg * (T * (K / 2 + K / 8));
        for (size_t u = 0; u < nb; ++u) {
            uint8_t * t = base + u * (T * 20);
            memcpy(t + rl * 4, rowbuf + u * 4, 4);
            uint8_t * o = t + T * 4 + rl * 16;
            const uint8_t * q = rowbuf + nb * 4 + u * 16;
            for (int l = 0; l < 16; ++l) {
                const uint8_t lo = q[l] & 0xF, hi = q[l] >> 4;
                if (l & 1) { o[l / 2] |= (uint8_t) (lo << 4); o[8 + l / 2] |= (uint8_t) (hi << 4); }
                else { o[l / 2] = lo; o[8 + l / 2] = hi; }
            }
        }
    } else if (fmt == F_N4TL) {
        // 4-bit codebook (IQ4_NL/IQ4_XS): per 32-weight unit, T half scales + T * 16 consecutive-pair nibble bytes
        uint8_t * base = dst + tg * (T * (K / 2 + K / 16));
        for (size_t u = 0; u < nb; ++u) {
            uint8_t * t = base + u * (T * 18);
            memcpy(t + rl * 2, rowbuf + u * 4, 2);   // scale a only (b is 0)
            uint8_t * o = t + T * 2 + rl * 16;
            const uint8_t * q = rowbuf + nb * 4 + u * 16;
            for (int l = 0; l < 16; ++l) {
                const uint8_t lo = q[l] & 0xF, hi = q[l] >> 4;
                if (l & 1) { o[l / 2] |= (uint8_t) (lo << 4); o[8 + l / 2] |= (uint8_t) (hi << 4); }
                else { o[l / 2] = lo; o[8 + l / 2] = hi; }
            }
        }
    } else if (fmt == F_N5L) {
        // 5-bit (Q5_K): per 32-weight unit, T half2 (a,b) + T uint32 high bits + T * 16 nibble bytes
        uint8_t * base = dst + tg * (T * (K / 2 + K / 4));
        for (size_t u = 0; u < nb; ++u) {
            uint8_t * t = base + u * (T * 24);
            memcpy(t + rl * 4, rowbuf + u * 4, 4);
            memcpy(t + T * 4 + rl * 4, rowbuf + nb * 4 + u * 4, 4);
            memcpy(t + T * 8 + rl * 16, rowbuf + nb * 8 + u * 16, 16);
        }
    } else if (fmt == F_Q8ST) {
        // 8-bit with 16-weight scales (Q6_K/Q3_K/IQ3_S): per 16-weight half-unit, T half scales + T * 16 int8 codes
        const size_t nb16 = K / 16;
        uint8_t * base = dst + tg * (T * (K + K / 8));
        for (size_t u = 0; u < nb16; ++u) {
            uint8_t * t = base + u * (T * 18);
            memcpy(t + rl * 2, rowbuf + u * 2, 2);
            memcpy(t + T * 2 + rl * 16, rowbuf + nb16 * 2 + u * 16, 16);
        }
    }
}

// Direct raw-GGUF super-block packers for compact tiled K-quants (F_Q4KT, F_Q5KT, F_Q6KT).
inline void pack_q4kt_row(const uint8_t * src, size_t srcRow, size_t dstRow, size_t K, size_t T, uint8_t * dst) {
    const size_t nsb = K / 256, unitB = T * 18, sbB = T * 4 + 8 * unitB;
    uint8_t * tile = dst + (dstRow / T) * (nsb * sbB);
    const size_t ri = dstRow % T;
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = src + ((srcRow * K) / 256 + sb) * 144;
        uint8_t * sbDst = tile + sb * sbB;
        put_half(sbDst + ri * 4, half_at(blk));
        put_half(sbDst + ri * 4 + 2, -half_at(blk + 2));
        const uint8_t * sc = blk + 4, * ql = blk + 16;
        for (int j = 0; j < 4; ++j) {
            for (int h = 0; h < 2; ++h) {
                const int iu = j * 2 + h;
                uint8_t s6, m6;
                k4_scale_min(iu, sc, &s6, &m6);
                uint8_t * uDst = sbDst + T * 4 + (size_t) iu * unitB;
                uDst[ri * 2] = s6;
                uDst[ri * 2 + 1] = m6;
                uint8_t * o = uDst + T * 2 + ri * 16;
                const uint8_t * q = ql + j * 32;
                const int shift = h * 4;
                for (int l = 0; l < 16; ++l) {
                    const uint8_t n0 = (q[2 * l] >> shift) & 0xF;
                    const uint8_t n1 = (q[2 * l + 1] >> shift) & 0xF;
                    o[l] = (uint8_t) (n0 | (n1 << 4));
                }
            }
        }
    }
}

inline void pack_q5kt_row(const uint8_t * src, size_t srcRow, size_t dstRow, size_t K, size_t T, uint8_t * dst) {
    const size_t nsb = K / 256, unitB = T * 22, sbB = T * 4 + 8 * unitB;
    uint8_t * tile = dst + (dstRow / T) * (nsb * sbB);
    const size_t ri = dstRow % T;
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = src + ((srcRow * K) / 256 + sb) * 176;
        uint8_t * sbDst = tile + sb * sbB;
        put_half(sbDst + ri * 4, half_at(blk));
        put_half(sbDst + ri * 4 + 2, -half_at(blk + 2));
        const uint8_t * sc = blk + 4, * qh = blk + 16, * ql = blk + 48;
        for (int j = 0; j < 4; ++j) {
            for (int h = 0; h < 2; ++h) {
                const int iu = j * 2 + h;
                uint8_t s6, m6;
                k4_scale_min(iu, sc, &s6, &m6);
                uint8_t * uDst = sbDst + T * 4 + (size_t) iu * unitB;
                uDst[ri * 2] = s6;
                uDst[ri * 2 + 1] = m6;
                uint32_t bits = 0;
                for (int l = 0; l < 32; ++l) bits |= (uint32_t) ((qh[l] >> iu) & 1) << l;
                memcpy(uDst + T * 2 + ri * 4, &bits, 4);
                uint8_t * o = uDst + T * 6 + ri * 16;
                const uint8_t * q = ql + j * 32;
                const int shift = h * 4;
                for (int l = 0; l < 16; ++l) {
                    const uint8_t n0 = (q[2 * l] >> shift) & 0xF;
                    const uint8_t n1 = (q[2 * l + 1] >> shift) & 0xF;
                    o[l] = (uint8_t) (n0 | (n1 << 4));
                }
            }
        }
    }
}

inline void pack_q6kt_row(const uint8_t * src, size_t srcRow, size_t dstRow, size_t K, size_t T, uint8_t * dst) {
    const size_t nsb = K / 256, unitB = T * 26, sbB = T * 2 + 8 * unitB;
    uint8_t * tile = dst + (dstRow / T) * (nsb * sbB);
    const size_t ri = dstRow % T;
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = src + ((srcRow * K) / 256 + sb) * 210;
        uint8_t * sbDst = tile + sb * sbB;
        memcpy(sbDst + ri * 2, blk + 208, 2);   // half d
        const uint8_t * ql = blk, * qh = blk + 128;
        const int8_t * sc = (const int8_t *) (blk + 192);
        for (int n = 0; n < 2; ++n, ql += 64, qh += 32, sc += 8) {
            uint8_t q6[4][32];
            for (int l = 0; l < 32; ++l) {
                q6[0][l] = (uint8_t) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4));
                q6[1][l] = (uint8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4));
                q6[2][l] = (uint8_t) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
                q6[3][l] = (uint8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
            }
            for (int q = 0; q < 4; ++q) {
                const int iu = n * 4 + q;
                uint8_t * uDst = sbDst + T * 2 + (size_t) iu * unitB;
                ((int8_t *) uDst)[ri * 2]     = sc[q * 2];
                ((int8_t *) uDst)[ri * 2 + 1] = sc[q * 2 + 1];
                uint8_t * oql = uDst + T * 2 + ri * 16;
                uint8_t * oqh = uDst + T * 18 + ri * 8;
                for (int l = 0; l < 16; ++l) oql[l] = (uint8_t) ((q6[q][2 * l] & 0xF) | ((q6[q][2 * l + 1] & 0xF) << 4));
                for (int l = 0; l < 8; ++l) {
                    oqh[l] = (uint8_t) (((q6[q][4 * l] >> 4) & 3)
                                      | (((q6[q][4 * l + 1] >> 4) & 3) << 2)
                                      | (((q6[q][4 * l + 2] >> 4) & 3) << 4)
                                      | (((q6[q][4 * l + 3] >> 4) & 3) << 6));
                }
            }
        }
    }
}

}  // namespace qw
