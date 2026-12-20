// Metal 4.1 kernels for the Qwen3.8-27B engine.
// Model dimensions are injected as preprocessor macros by the host (see engine.mm):
//   D (5120)  FF (17408)  NH (24)  NKV (4)  DH (256)  GKH (16)  GVH (48)  DS (128)  NCONV (4)  BMAX (16)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define SW 32                      // threads per SIMD group
#define DQ (NH * DH)               // attention output width (6144)
#define DKV (NKV * DH)             // K / V width per position (1024)
#define GQA (NH / NKV)             // query heads per KV head (6)
#define GQK (GKH * DS)             // delta-net q / k width (2048)
#define GV (GVH * DS)              // delta-net v width (6144)
#define GC (2 * GQK + GV)          // delta-net convolution channels (10240)
#define HSLOTS 32                  // slots of the per-layer position rings (power of two; >= 2 * BMAX)
#ifndef BMAX
#define BMAX 16                    // max tokens per generation pass
#endif
#ifndef M8T
#define M8T 64                     // rows per tile of tiled decode formats
#endif
#define Q8T_UNIT  (M8T * 34)       // 64 half scales + 64 * 32 int8
#define N4L_UNIT  (M8T * 20)       // 64 half2 (a, b) + 64 * 16 uint4b bytes
#define N4TL_UNIT (M8T * 18)       // 64 half scales + 64 * 16 codebook nibble bytes
#define N5L_UNIT  (M8T * 24)       // 64 half2 (a, b) + 64 uint high-bits + 64 * 16 nibble bytes
#define Q8ST_UNIT (M8T * 18)       // 64 half scales + 64 * 16 int8 (per 16-weight half-unit)
#define DN_SLICE 4352              // FF / 4 (34 * 128)

// all float4 accesses are 16-byte aligned by construction (row lengths and offsets are multiples of 4 floats)
static inline float4 ld4(device const float * p) { return *(device const float4 *) p; }
static inline void st4(device float * p, float4 v) { *(device float4 *) p = v; }
static inline float4 silu4(float4 x) { return x / (1.0f + exp(-x)); }
static inline float silu1(float x) { return x / (1.0f + exp(-x)); }
static inline half4 toh4(float4 v) { return half4(clamp(v, -65000.0f, 65000.0f)); }

// ------------------------------------------------------------------------------------------------
// weight conversion & format readers
// ------------------------------------------------------------------------------------------------

constant uint FC_B [[function_constant(0)]];      // tokens in the pass
constant uint FC_MODE [[function_constant(1)]];   // mat-vec epilogue: 0 store, 1 add
constant uint FC_FMT [[function_constant(2)]];    // weight row format (weights.h)

#define F_H    0   // K halves
#define F_Q8   1   // K/32 half scales, K int8
#define F_N4   2   // K/32 x (half a, half b), K nibbles: w = a * n + b
#define F_N4T  3   // same layout: w = a * kIQ4NL[n]
#define F_N5   4   // K/32 x (a, b), K/32 uints of high bits, K nibbles: w = a * n + b
#define F_T2   5   // K/64 half scales, K 2-bit codes: w = s * (c - 1)
#define F_Q8S  6   // K/16 half scales, K int8
#define F_Q8T  7   // tiled 8-bit (M8T rows/tile)
#define F_N4L  8   // tiled linear 4-bit (M8T rows/tile, consecutive nibbles)
#define F_N4TL 9   // tiled 4-bit codebook (M8T rows/tile)
#define F_N5L  10  // tiled 5-bit (M8T rows/tile)
#define F_Q8ST 11  // tiled 8-bit 16-weight scales (M8T rows/tile)

constant float kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constant int8_t kIQ4NL_i8[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline uint fmt_row_bytes(const uint K) {
    if (FC_FMT == F_H) return K * 2;
    if (FC_FMT == F_Q8 || FC_FMT == F_Q8T) return K + K / 16;
    if (FC_FMT == F_N5 || FC_FMT == F_N5L) return K / 2 + K / 4;
    if (FC_FMT == F_T2) return K / 4 + K / 32;
    if (FC_FMT == F_Q8S || FC_FMT == F_Q8ST) return K + K / 8;
    if (FC_FMT == F_N4TL) return K / 2 + K / 16;
    return K / 2 + K / 8;
}

// the 32 weights of unit u of row r of buffer W (nb = K / 32 units) as 8 float4
static inline void unit_w_at(device const uchar * W, const uint r, const uint K, const uint nb, const uint u, thread float4 * w) {
    if (FC_FMT == F_Q8T) {
        device const uchar * t = W + (ulong) (r / M8T) * (M8T * (K + K / 16)) + (ulong) u * Q8T_UNIT;
        const float s = float(((device const half *) t)[r % M8T]);
        device const packed_char4 * q = (device const packed_char4 *) (t + 2 * M8T + (r % M8T) * 32);
        for (uint i = 0; i < 8; ++i) w[i] = float4(char4(q[i])) * s;
        return;
    }
    if (FC_FMT == F_N4L) {
        device const uchar * t = W + (ulong) (r / M8T) * (M8T * (K / 2 + K / 8)) + (ulong) u * N4L_UNIT;
        const float2 ab = float2(((device const half2 *) t)[r % M8T]);
        device const uchar * q = t + 4 * M8T + (r % M8T) * 16;
        for (uint i = 0; i < 8; ++i) {
            const uchar b0 = q[i * 2], b1 = q[i * 2 + 1];
            w[i] = float4(b0 & 15u, b0 >> 4, b1 & 15u, b1 >> 4) * ab.x + ab.y;
        }
        return;
    }
    if (FC_FMT == F_N4TL) {
        device const uchar * t = W + (ulong) (r / M8T) * (M8T * (K / 2 + K / 16)) + (ulong) u * N4TL_UNIT;
        const float s = float(((device const half *) t)[r % M8T]);
        device const packed_uchar4 * q = (device const packed_uchar4 *) (t + 2 * M8T + (r % M8T) * 16);
        for (uint c = 0; c < 4; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            const uint4 lo = by & 15u, hi = by >> 4;
            w[c]     = float4(kIQ4NL[lo.x], kIQ4NL[lo.y], kIQ4NL[lo.z], kIQ4NL[lo.w]) * s;
            w[4 + c] = float4(kIQ4NL[hi.x], kIQ4NL[hi.y], kIQ4NL[hi.z], kIQ4NL[hi.w]) * s;
        }
        return;
    }
    if (FC_FMT == F_N5L) {
        device const uchar * t = W + (ulong) (r / M8T) * (M8T * (K / 2 + K / 4)) + (ulong) u * N5L_UNIT;
        const uint rl = r % M8T;
        const float2 ab = float2(((device const half2 *) t)[rl]);
        const uint hb = ((device const uint *) (t + 4 * M8T))[rl];
        device const packed_uchar4 * q = (device const packed_uchar4 *) (t + 8 * M8T + rl * 16);
        for (uint c = 0; c < 4; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            uint4 lo = (by & 15u) | (((uint4(hb) >> (c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4);
            uint4 hi = (by >> 4)  | (((uint4(hb) >> (16 + c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4);
            w[c]     = float4(lo) * ab.x + ab.y;
            w[4 + c] = float4(hi) * ab.x + ab.y;
        }
        return;
    }
    if (FC_FMT == F_Q8ST) {
        device const uchar * base = W + (ulong) (r / M8T) * (M8T * (K + K / 8));
        const uint rl = r % M8T;
        for (uint h = 0; h < 2; ++h) {
            device const uchar * t = base + (ulong) (u * 2 + h) * Q8ST_UNIT;
            const float s = float(((device const half *) t)[rl]);
            device const packed_char4 * q = (device const packed_char4 *) (t + 2 * M8T + rl * 16);
            for (uint i = 0; i < 4; ++i) w[h * 4 + i] = float4(char4(q[i])) * s;
        }
        return;
    }
    device const uchar * row = W + (ulong) r * fmt_row_bytes(K);
    if (FC_FMT == F_H) {
        device const half4 * q = (device const half4 *) row + u * 8;
        for (uint i = 0; i < 8; ++i) w[i] = float4(q[i]);
    } else if (FC_FMT == F_Q8) {
        const float s = float(((device const half *) row)[u]);
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 2) + u * 8;
        for (uint i = 0; i < 8; ++i) w[i] = float4(char4(q[i])) * s;
    } else if (FC_FMT == F_Q8S) {
        const float2 s = float2(((device const half2 *) row)[u]);
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 4) + u * 8;
        for (uint i = 0; i < 4; ++i) w[i] = float4(char4(q[i])) * s.x;
        for (uint i = 4; i < 8; ++i) w[i] = float4(char4(q[i])) * s.y;
    } else if (FC_FMT == F_T2) {
        const float s = float(((device const half *) row)[u >> 1]);
        device const packed_uchar4 * q = (device const packed_uchar4 *) (row + nb) + u * 2;
        for (uint c = 0; c < 2; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            w[c * 4 + 0] = (float4((uint4(by.x) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 1] = (float4((uint4(by.y) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 2] = (float4((uint4(by.z) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 3] = (float4((uint4(by.w) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
        }
    } else {
        const float2 ab = float2(((device const half2 *) row)[u]);
        device const uchar * codes = row + nb * 4 + (FC_FMT == F_N5 ? nb * 4 : 0);
        device const packed_uchar4 * q = (device const packed_uchar4 *) codes + u * 4;
        uint hb = 0;
        if (FC_FMT == F_N5) hb = ((device const uint *) (row + nb * 4))[u];
        for (uint c = 0; c < 4; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            uint4 lo = by & 15u, hi = by >> 4;
            if (FC_FMT == F_N5) {
                lo |= ((uint4(hb) >> (c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4;
                hi |= ((uint4(hb) >> (16 + c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4;
            }
            if (FC_FMT == F_N4T) {
                w[c]     = float4(kIQ4NL[lo.x], kIQ4NL[lo.y], kIQ4NL[lo.z], kIQ4NL[lo.w]) * ab.x;
                w[4 + c] = float4(kIQ4NL[hi.x], kIQ4NL[hi.y], kIQ4NL[hi.z], kIQ4NL[hi.w]) * ab.x;
            } else {
                w[c]     = float4(lo) * ab.x + ab.y;
                w[4 + c] = float4(hi) * ab.x + ab.y;
            }
        }
    }
}

struct HadArgs { uint N; uint lds; uint pad0; uint pad1; };

kernel void k_hadamard(constant HadArgs & a, device half * buf, device const float * signs,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    device half4 * p = (device half4 *) (buf + (ulong) tg.y * a.lds + tg.x * 1024 + tis * 32);
    device const float * s = signs + tg.x * 1024 + tis * 32;
    float4 w[8];
    for (uint i = 0; i < 8; ++i) {
        float4 v = float4(p[i]) * ld4(s + i * 4);
        v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        w[i] = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    }
    for (uint m = 1; m < 8; m <<= 1)
        for (uint i = 0; i < 8; ++i)
            if (!(i & m)) {
                const float4 x = w[i], y = w[i | m];
                w[i] = x + y; w[i | m] = x - y;
            }
    for (ushort m = 1; m < 32; m <<= 1)
        for (uint i = 0; i < 8; ++i) {
            const float4 o = simd_shuffle_xor(w[i], m);
            w[i] = (tis & m) ? o - w[i] : w[i] + o;
        }
    for (uint i = 0; i < 8; ++i) p[i] = toh4(w[i] * 0.03125f);
}

struct XArgs { uint rows; uint K; uint dstRow0; uint dstStep; };

kernel void k_expand(constant XArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nb = a.K / 32;
    if (gid.x >= nb || gid.y >= a.rows) return;
    float4 w[8];
    unit_w_at(src, gid.y, a.K, nb, gid.x, w);
    device half4 * o = (device half4 *) (dst + (ulong) (a.dstRow0 + gid.y * a.dstStep) * a.K + gid.x * 32);
    for (uint i = 0; i < 8; ++i) o[i] = half4(w[i]);
}

// ------------------------------------------------------------------------------------------------
// GEMM (FP16 fallback & MTP): C[n, m] = sum_k B[n, k] * A[m, k]
// ------------------------------------------------------------------------------------------------

struct GemmArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint pad0; uint pad1; uint pad2; };

#define TILE 64
kernel void k_gemm_hh_f(constant GemmArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                        uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * TILE, m0 = tg.x * TILE;
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cT.store(tD);
}

struct GemmSArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint k0; uint ks; uint acc; };

kernel void k_gemm_hh_f_s(constant GemmSArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                          uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * TILE, m0 = tg.x * TILE;
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb + a.k0, dextents<int32_t, 2>((int) a.ks, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K + a.k0, dextents<int32_t, 2>((int) a.ks, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    if (a.acc) {
        cT.load(tD);
    } else {
        for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    mm.run(tB, tA, cT);
    cT.store(tD);
}

// ------------------------------------------------------------------------------------------------
// Metal 4.1 INT8 Neural Accelerator GEMM (~120 TOPS) + 2-pass Orthogonal Hadamard
// ------------------------------------------------------------------------------------------------

static inline float4 rad4_sign(uint base_idx, uint salt) {
    uint4 idx = uint4(base_idx) + uint4(0, 1, 2, 3);
    uint4 h = (idx ^ salt) * 2654435761u;
    h ^= h >> 16;
    return select(float4(1.0f), float4(-1.0f), (h & 1u) != 0u);
}

static inline float4 fwht128_sg(float4 v, ushort lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort d = 1; d < 32; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = (lane & d) ? (o - v) : (v + o);
    }
    return v * 0.08838834764831845f; // 1 / sqrt(128)
}

static inline void had2_quant_from_regs(thread float4 * vals, uint B, ushort sg, ushort lane,
                                        threadgroup half4 * smem, threadgroup float * smx,
                                        device int8_t * dstQ, device float * dstS) {
    uint cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        float4 v = fwht128_sg(vals[cnt] * rad4_sign(b * 128u + uint(lane) * 4u, 0u), lane);
        uint bp = (b + 17u * uint(lane)) % B;
        smem[bp * 32u + uint(lane)] = toh4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = 0.0f;
    cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        float4 v = float4(smem[b * 32u + uint(lane)]);
        v = fwht128_sg(v * rad4_sign(b * 128u + uint(lane) * 4u, 0x9E3779B9u), lane);
        vals[cnt] = v;
        float4 av = abs(v);
        mx = max(mx, max(max(av.x, av.y), max(av.z, av.w)));
    }
    mx = simd_max(mx);
    if (lane == 0) smx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = max(max(max(smx[0], smx[1]), max(smx[2], smx[3])),
                    max(max(smx[4], smx[5]), max(smx[6], smx[7])));
    const float sc = gmx * (1.0f / 127.0f);
    const float inv = gmx > 0.0f ? (127.0f / gmx) : 0.0f;
    if (sg == 0 && lane == 0) *dstS = sc;
    cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        int4 qi = int4(rint(clamp(vals[cnt] * inv, -127.0f, 127.0f)));
        *(device char4 *)(dstQ + b * 128u + uint(lane) * 4u) = char4(qi);
    }
}

struct GemmI8Args { uint N; uint M; uint K; uint ldc; uint k0; uint ks; uint nb; uint acc; };

template <typename OutT, int TN, int NSG>
static inline void run_gemm_i8(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                               device int8_t * Ap, device const float * sw, device OutT * Cp,
                               uint3 tg, ushort tid, threadgroup float * tsw, threadgroup float * tsx) {
    const int n0 = tg.y * TN, m0 = tg.x * 128;
    const int K = (int) a.K, ks = (int) a.ks;
    const uint u = a.k0 / a.ks;
    if (tid < 128) tsw[tid] = sw[(ulong)(m0 + tid) * a.nb + u];
    if (tid < TN) tsx[tid] = (n0 + (int) tid < (int) a.N) ? sx[(ulong)(n0 + tid) * a.nb + u] : 0.0f;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TN, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> mm;
    auto tB = tensor(Bp + (ulong) n0 * K + a.k0, extents<int32_t, dynamic_extent, TN>(ks), array<int, 2>({1, K}));
    auto tA = tensor(Ap + (ulong) m0 * K + a.k0, extents<int32_t, dynamic_extent, 128>(ks), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    mm.run(tB, tA, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto cF = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), OutT>();
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, extents<int32_t, 128, TN>(), array<int, 2>({1, (int) a.ldc}));
    if (a.acc) {
        cF.load(tD);
        #pragma unroll
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            auto idx = cT.get_multidimensional_index(i);
            cF[i] = OutT(float(cF[i]) + float(cT[i]) * (tsw[min((ushort) idx[0], (ushort) 127)] * tsx[min((ushort) idx[1], (ushort) (TN - 1))]));
        }
    } else {
        #pragma unroll
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            auto idx = cT.get_multidimensional_index(i);
            float v = float(cT[i]) * (tsw[min((ushort) idx[0], (ushort) 127)] * tsx[min((ushort) idx[1], (ushort) (TN - 1))]);
            cF[i] = OutT(sizeof(OutT) == 2 ? clamp(v, -65000.0f, 65000.0f) : v);
        }
    }
    cF.store(tD);
}

kernel void k_gemm_i8(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                      device int8_t * Ap, device const float * sw, device float * Cp,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[128];
    run_gemm_i8<float, 128, 8>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}
kernel void k_gemm_i8_64(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                         device int8_t * Ap, device const float * sw, device float * Cp,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[64];
    run_gemm_i8<float, 64, 4>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}
kernel void k_gemm_i8_h(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                        device int8_t * Ap, device const float * sw, device half * Cp,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[128];
    run_gemm_i8<half, 128, 8>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}
kernel void k_gemm_i8_h64(constant GemmI8Args & a, device int8_t * Bp, device const float * sx,
                          device int8_t * Ap, device const float * sw, device half * Cp,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[64];
    run_gemm_i8<half, 64, 4>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}

// ------------------------------------------------------------------------------------------------
// per-token kernels (prefill & generation)
// ------------------------------------------------------------------------------------------------

struct NormArgs { uint N; float eps; uint hasAdd; uint wantF; uint ldo; uint emitXS; uint pad1; uint pad2; };

kernel void k_add_norm(constant NormArgs & a, device float * cur, device const float * add, device const float * w,
                       device half * outH, device float * outF,
                       uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const uint n = tg.x;
    device float * c = cur + (ulong) n * D;
    float ss = 0;
    if (a.hasAdd) {
        device const float * ad = add + (ulong) n * D;
        for (uint i = ti; i < D; i += SW) { const float v = c[i] + ad[i]; c[i] = v; ss += v * v; }
    } else {
        for (uint i = ti; i < D; i += SW) { const float v = c[i]; ss += v * v; }
    }
    ss = simd_sum(ss);
    const float inv = 1.0f / sqrt(ss / D + a.eps);
    device half * o = outH + (ulong) n * a.ldo;
    for (uint i = ti; i < D; i += SW) {
        const float v = c[i] * inv * w[i];
        o[i] = half(v);
        if (a.wantF) outF[(ulong) n * D + i] = v;
    }
}

// Fused prefill residual add + RMSNorm + 2-pass Hadamard INT8 quantization (256 threads = 8 SG per token, D = 5120 -> 40 blocks)
kernel void k_resnorm_q8(constant NormArgs & a, device float * cur, device const float * add, device const float * w,
                         device int8_t * outQ, device float * outS,
                         uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[D / 4];
    threadgroup float smx[8];
    const uint n = tg.x, B = D / 128; // 40
    device float * c = cur + (ulong) n * D;
    float4 vals[5];
    float ss = 0.0f;
    uint cnt = 0;
    if (a.hasAdd) {
        device const float * ad = add + (ulong) n * D;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off) + ld4(ad + off);
            st4(c + off, cv);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
    } else {
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) smx[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = smx[0] + smx[1] + smx[2] + smx[3] + smx[4] + smx[5] + smx[6] + smx[7];
    const float inv = rsqrt(tot * (1.0f / float(D)) + a.eps);
    cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        const uint off = b * 128u + uint(lane) * 4u;
        vals[cnt] = vals[cnt] * inv * ld4(w + off);
    }
    had2_quant_from_regs(vals, B, sg, lane, smem, smx, outQ + (ulong) n * D, outS + n);
}

// Quantize half rows [N, K] into nb = K / KS slices of 2-pass Hadamard INT8 (KS <= DQ = 6144 -> 48 blocks)
struct QuantHQ8Args { uint N; uint K; uint KS; uint pad; };
kernel void k_quant_h_q8(constant QuantHQ8Args & a, device const half * src, device int8_t * outQ, device float * outS,
                         uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[DQ / 4];
    threadgroup float smx[8];
    const uint n = tg.x, nb = a.K / a.KS, B = a.KS / 128;
    device const half * row = src + (ulong) n * a.K;
    for (uint u = 0; u < nb; ++u) {
        if (u > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 vals[6];
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt)
            vals[cnt] = float4(*(device const half4 *)(row + u * a.KS + b * 128u + uint(lane) * 4u));
        had2_quant_from_regs(vals, B, sg, lane, smem, smx, outQ + (ulong) n * a.K + u * a.KS, outS + (ulong) n * nb + u);
    }
}

// Fused decode residual add + RMSNorm + optional float out + optional 32-element unit sums `xs` (256 threads/token)
kernel void d_resnorm(constant NormArgs & a, device float * cur, device const float * add, device const float * w,
                      device half * outH, device float * outF, device float * xs,
                      uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint n = tg.x, B = D / 128; // 40
    device float * c = cur + (ulong) n * D;
    float4 vals[5];
    float ss = 0.0f;
    uint cnt = 0;
    if (a.hasAdd) {
        device const float * ad = add + (ulong) n * D;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off) + ld4(ad + off);
            st4(c + off, cv);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
    } else {
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = b * 128u + uint(lane) * 4u;
            float4 cv = ld4(c + off);
            vals[cnt] = cv;
            ss += dot(cv, cv);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    const float inv = 1.0f / sqrt(tot / float(D) + a.eps);
    device half * o = outH + (ulong) n * a.ldo;
    cnt = 0;
    for (uint b = sg; b < B; b += 8, ++cnt) {
        const uint off = b * 128u + uint(lane) * 4u;
        const float4 v = vals[cnt] * inv * ld4(w + off);
        const half4 h = toh4(v);
        *(device half4 *)(o + off) = h;
        if (a.wantF) st4(outF + (ulong) n * D + off, v);
        if (a.emitXS) {
            float us = float(h.x) + float(h.y) + float(h.z) + float(h.w);
            us += simd_shuffle_xor(us, 1);
            us += simd_shuffle_xor(us, 2);
            us += simd_shuffle_xor(us, 4);
            if ((lane & 7) == 0) xs[n * (FF / 32) + b * 4u + (uint(lane) >> 3)] = us;
        }
    }
}

// delta-net gates
struct GatesArgs { uint N; uint ldp; uint col; uint slot0; uint mask; uint pad0; uint pad1; uint pad2; };

kernel void k_gdn_gates(constant GatesArgs & a, device const float * P, device const float * dtb, device const float * av,
                        device float * GB, uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.x, n = gid.y;
    if (h >= GVH || n >= a.N) return;
    device const float * row = P + (ulong) n * a.ldp + a.col;
    const float beta = 1.0f / (1.0f + exp(-row[h]));
    const float x = row[GVH + h] + dtb[h];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    device float * o = GB + (ulong) ((a.slot0 + n) & a.mask) * (2 * GVH);
    o[h] = exp(sp * av[h]);
    o[GVH + h] = beta;
}

struct GPrepArgs { uint N; int pos0; uint ldp; uint slot0; uint mask; float eps; uint pad0; uint pad1; };

kernel void k_gdn_prep(constant GPrepArgs & a, device const float * P, device const float * convw, device const float * hist,
                       device float * CQ, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint g = tg.x, n = tg.y;
    const uint c = g * DS + tis * 4;
    float4 acc = 0;
    for (uint j = 0; j < NCONV; ++j) {
        const int t = (int) n - (NCONV - 1) + (int) j;
        float4 x = 0;
        if (t >= 0) {
            x = ld4(P + (ulong) t * a.ldp + c);
        } else {
            const int ap = a.pos0 + t;
            if (ap >= 0) x = ld4(hist + (ulong) (ap & (HSLOTS - 1)) * GC + c);
        }
        const float4 wj = float4(convw[c * NCONV + j], convw[(c + 1) * NCONV + j], convw[(c + 2) * NCONV + j], convw[(c + 3) * NCONV + j]);
        acc += x * wj;
    }
    float4 y = silu4(acc);
    if (g < 2 * GKH) {
        const float ss = simd_sum(dot(y, y));
        y *= 1.0f / sqrt(ss + a.eps);
    }
    st4(CQ + (ulong) ((a.slot0 + n) & a.mask) * GC + c, y);
}

struct HistArgs { uint N; uint pos0; uint ldp; uint n0; };

kernel void k_hist_store(constant HistArgs & a, device const float * P, device float * hist, uint2 gid [[thread_position_in_grid]]) {
    const uint n = a.n0 + gid.y;
    if (gid.x >= GC / 4 || n >= a.N) return;
    st4(hist + (ulong) ((a.pos0 + n) & (HSLOTS - 1)) * GC + gid.x * 4, ld4(P + (ulong) n * a.ldp + gid.x * 4));
}

struct GdnArgs { uint nSteps; uint slot0; uint mask; uint storeAfter; uint outFrom; uint ldo; float scale; uint snapAfter; };

#ifndef GCOL
#define GCOL 8
#endif

kernel void k_gdn(constant GdnArgs & a, device const float * CQ, device const float * GB, device float * S, device float * O,
                  device float * snap,
                  uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint j0 = tg.x * GCOL, h = tg.y, kh = h % GKH;
    device float * sp = S + ((ulong) (h * DS + j0) * DS + tis * 4);
    float4 s[GCOL];
    for (uint c = 0; c < GCOL; ++c) s[c] = ld4(sp + c * DS);
    for (uint t = 0; t < a.nSteps; ++t) {
        const uint slot = (a.slot0 + t) & a.mask;
        device const float * row = CQ + (ulong) slot * GC;
        const float4 k = ld4(row + GQK + kh * DS + tis * 4);
        device const float * vp = row + 2 * GQK + h * DS + j0;
        device const float * gb = GB + (ulong) slot * (2 * GVH);
        const float d = gb[h], beta = gb[GVH + h];
        for (uint c = 0; c < GCOL; ++c) {
            s[c] *= d;
            const float p = simd_sum(dot(s[c], k));
            s[c] += k * ((vp[c] - p) * beta);
        }
        if (t >= a.outFrom) {
            const float4 q = ld4(row + kh * DS + tis * 4);
            device float * op = O + (ulong) (t - a.outFrom) * a.ldo + h * DS + j0;
            for (uint c = 0; c < GCOL; ++c) {
                const float o = simd_sum(dot(s[c], q)) * a.scale;
                if (tis == 0) op[c] = o;
            }
        }
        if (t + 1 == a.storeAfter) for (uint c = 0; c < GCOL; ++c) st4(sp + c * DS, s[c]);
        if (t + 1 == a.snapAfter) for (uint c = 0; c < GCOL; ++c) st4(snap + ((ulong) (h * DS + j0 + c) * DS + tis * 4), s[c]);
    }
}

struct GPostArgs { uint N; uint ldp; uint zcol; uint ldo; float eps; uint grouped; uint pad1; uint pad2; };

kernel void k_gdn_post(constant GPostArgs & a, device const float * O, device const float * P, device const float * w,
                       device half * outH, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, n = tg.y;
    const uint c = h * DS + tis * 4;
    const float4 o = ld4(O + (ulong) n * GV + c);
    const float ss = simd_sum(dot(o, o));
    const float inv = 1.0f / sqrt(ss / DS + a.eps);
    const float4 z = ld4(P + (ulong) n * a.ldp + a.zcol + c);
    const float4 y = o * inv * ld4(w + tis * 4) * silu4(z);
    const uint slot = a.grouped ? h / GKH + (GVH / GKH) * (h % GKH) : h;
    device half * d = outH + (ulong) n * a.ldo + slot * DS + tis * 4;
    *(device half4 *) d = toh4(y);
}

// FFN activation: H rows hold contiguous [gate (FF) | up (FF)]
struct ActArgs { uint N; uint pad0; uint pad1; uint pad2; };

kernel void k_act(constant ActArgs & a, device const float * H, device half * Ah, uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x >= FF / 4) return;
    device const float * h = H + (ulong) gid.y * 2 * FF;
    const float4 g = ld4(h + gid.x * 4), u = ld4(h + FF + gid.x * 4);
    ((device half4 *) (Ah + (ulong) gid.y * FF))[gid.x] = toh4(silu4(g) * u);
}

// Fused prefill FFN SwiGLU + 4-slice (4 x 4352 = 17408) 2-pass Hadamard INT8 quantization
kernel void k_act_q8(constant ActArgs & a, device const half * H, device int8_t * outQ, device float * outS,
                     uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 smem[DN_SLICE / 4];
    threadgroup float smx[8];
    const uint n = tg.x, nb = FF / DN_SLICE, B = DN_SLICE / 128; // nb = 4, B = 34
    device const half * h = H + (ulong) n * 2 * FF;
    for (uint u = 0; u < nb; ++u) {
        if (u > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 vals[5];
        uint cnt = 0;
        for (uint b = sg; b < B; b += 8, ++cnt) {
            const uint off = u * DN_SLICE + b * 128u + uint(lane) * 4u;
            const float4 g  = float4(*(device const half4 *)(h + off));
            const float4 up = float4(*(device const half4 *)(h + FF + off));
            vals[cnt] = clamp(silu4(g) * up, -65000.0f, 65000.0f);     // as k_act, which stores this product as halves
        }
        had2_quant_from_regs(vals, B, sg, lane, smem, smx, outQ + (ulong) n * FF + u * DN_SLICE, outS + (ulong) n * nb + u);
    }
}

// Fused decode SwiGLU on contiguous [gate (FF) | up (FF)] + 32-element unit sums `xs` (1 SG per 128 elements)
kernel void d_swiglu_xs(constant ActArgs & a, device const float * gu, device half * yh, device float * xs,
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.y, blk = tg.x;
    const uint off = blk * 128u + uint(lane) * 4u;
    device const float * row = gu + (ulong) b * (2 * FF);
    const float4 v = silu4(ld4(row + off)) * ld4(row + FF + off);
    const half4 h = toh4(v);
    *(device half4 *)(yh + (ulong) b * FF + off) = h;
    float us = float(h.x) + float(h.y) + float(h.z) + float(h.w);
    us += simd_shuffle_xor(us, 1);
    us += simd_shuffle_xor(us, 2);
    us += simd_shuffle_xor(us, 4);
    if ((lane & 7) == 0) xs[b * (FF / 32) + blk * 4u + (uint(lane) >> 3)] = us;
}

// attention inputs
struct APrepArgs { uint N; uint pos0; uint ldp; uint u0; float qscale; float eps; uint pad0; uint pad1; };

kernel void k_attn_prep(constant APrepArgs & a, device const float * P, device const float * qn, device const float * kn,
                        device const float * rope, device half * QG, device half * Kc, device half * Vc,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint u = tg.x + a.u0, n = tg.y;
    const ulong pos = a.pos0 + n;
    device const float * row = P + (ulong) n * a.ldp;
    if (u < NH + NKV) {
        const bool isq = u < NH;
        const uint h = isq ? u : u - NH;
        device const float * src = row + (isq ? h * 2 * DH : 2 * DQ + h * DH);
        device const float * w = isq ? qn : kn;
        float x[DH / SW];
        float ss = 0;
        for (uint m = 0; m < DH / SW; ++m) { x[m] = src[tis + SW * m]; ss += x[m] * x[m]; }
        ss = simd_sum(ss);
        const float inv = 1.0f / sqrt(ss / DH + a.eps) * (isq ? a.qscale : 1.0f);
        for (uint m = 0; m < DH / SW; ++m) x[m] *= inv * w[tis + SW * m];
        const float2 cs = float2(rope[(ulong) n * 2 * SW + tis * 2], rope[(ulong) n * 2 * SW + tis * 2 + 1]);
        const float x0 = x[0] * cs.x - x[1] * cs.y, x1 = x[0] * cs.y + x[1] * cs.x;
        x[0] = x0; x[1] = x1;
        device half * o = isq ? QG + (((ulong) (h / GQA) * a.N + n) * GQA + (h % GQA)) * DH
                              : Kc + pos * DKV + h * DH;
        for (uint m = 0; m < DH / SW; ++m) o[tis + SW * m] = half(x[m]);
    } else {
        const uint h = u - NH - NKV;
        device const float * src = row + 2 * DQ + DKV + h * DH;
        device half * o = Vc + pos * DKV + h * DH;
        for (uint m = 0; m < DH / SW; ++m) o[tis + SW * m] = half(src[tis + SW * m]);
    }
}

// ------------------------------------------------------------------------------------------------
// attention (prompt processing): flash attention on MPP matmul with static key extents
// ------------------------------------------------------------------------------------------------

struct AttnArgs { uint N; uint pos0; uint ldp; uint pad; };

#ifndef AQ
#define AQ 32
#endif
#ifndef AC
#define AC 128
#endif
#ifndef ANSG
#define ANSG 4
#endif
#define ANQ (AQ / ANSG)

kernel void k_attn_mpp(constant AttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                       device const float * P, device half * Out,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                       ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ss[AQ * AC];
    threadgroup half sp[AQ * AC];
    threadgroup float sr[AQ];
    threadgroup int sf[1];

    const uint q0 = tg.x * AQ, h = tg.y, hk = h / GQA;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nq = min((uint) AQ, a.N - q0);
    const uint pFirst = a.pos0 + q0, pLast = pFirst + nq - 1;

    float M[ANQ], S[ANQ];
    for (uint jj = 0; jj < ANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + ((ulong) hk * a.N + q0) * (GQA * DH) + (h % GQA) * DH,
                     dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, GQA * DH}));
    auto ts = tensor(ss, extents<int32_t, AC, AQ>(), array<int, 2>({1, AC}));
    auto tp = tensor(sp, extents<int32_t, AC, AQ>(), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int it = 0;
    for (uint kb = 0; kb <= pLast; kb += AC) {
        ++it;
        {
            auto tk = tensor((device half *) Kc + (ulong) kb * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            const uint p = pFirst + j;
            float s[AC / SW];
            bool ok[AC / SW];
            float m = M[jj];
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const uint c = ii * SW + tiisg;
                const uint kp = kb + c;
                ok[ii] = j < nq && kp <= p;
                s[ii] = -FLT_MAX / 2;
                if (ok[ii]) {
                    s[ii] = ss[j * AC + c];
                    m = max(m, s[ii]);
                }
            }
            m = simd_max(m);
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = it;
            }
            float sum = 0;
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const half pr = ok[ii] ? half(exp(s[ii] - M[jj])) : half(0);
                sp[j * AC + ii * SW + tiisg] = pr;
                sum += float(pr);
            }
            S[jj] = S[jj] * ms + simd_sum(sum);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }
        {
            auto tv = tensor((device half *) Vc + (ulong) kb * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint jj = 0; jj < ANQ; ++jj) {
        const uint j = jj * ANSG + sgitg;
        if (tiisg == 0) sr[j] = j < nq ? 1.0f / S[jj] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) {
                const float g = P[(ulong) (q0 + j) * a.ldp + h * 2 * DH + DH + idx[0]];
                Out[(ulong) (q0 + j) * DQ + h * DH + idx[0]] = half(co[i] * sr[j] / (1.0f + exp(-g)));
            }
        }
    }
}

// ================================================================================================
// generation path (1..BMAX tokens per pass)
// ================================================================================================

#define PSZ (DH + 4)
struct DAttnArgs { uint pos0; uint nChunks; uint chunkKeys; uint ldp; uint ldo; uint pad0; uint pad1; uint pad2; };

kernel void d_attn_chunk(constant DAttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                         device float * part, device const float * P, device half * Out,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                         ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ss[AQ * AC];
    threadgroup half sp[AQ * AC];
    threadgroup float sr[AQ];
    threadgroup int sf[1];

    const uint rows = FC_B * GQA;
    const uint nTiles = (rows + AQ - 1) / AQ;
    const uint chunk = tg.x, hk = tg.y / nTiles, qt = tg.y % nTiles;
    const uint r0 = qt * AQ;
    const uint nq = min((uint) AQ, rows - r0);
    const ushort tiitg = sgitg * SW + tiisg;
    const uint pLast = a.pos0 + FC_B - 1;

    float M[ANQ], S[ANQ];
    for (uint jj = 0; jj < ANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + ((ulong) hk * rows + r0) * DH, dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, DH}));
    auto ts = tensor(ss, extents<int32_t, AC, AQ>(), array<int, 2>({1, AC}));
    auto tp = tensor(sp, extents<int32_t, AC, AQ>(), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kEnd = min((chunk + 1) * a.chunkKeys, pLast + 1);
    int it = 0;
    for (uint kb = chunk * a.chunkKeys; kb < kEnd; kb += AC) {
        ++it;
        {
            auto tk = tensor((device half *) Kc + (ulong) kb * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            const uint p = a.pos0 + (r0 + j) / GQA;
            float s[AC / SW];
            bool ok[AC / SW];
            float m = M[jj];
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const uint c = ii * SW + tiisg;
                const uint kp = kb + c;
                ok[ii] = j < nq && kp <= p;
                s[ii] = -FLT_MAX / 2;
                if (ok[ii]) {
                    s[ii] = ss[j * AC + c];
                    m = max(m, s[ii]);
                }
            }
            m = simd_max(m);
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = it;
            }
            float sum = 0;
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const half pr = ok[ii] ? half(exp(s[ii] - M[jj])) : half(0);
                sp[j * AC + ii * SW + tiisg] = pr;
                sum += float(pr);
            }
            S[jj] = S[jj] * ms + simd_sum(sum);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }
        {
            auto tv = tensor((device half *) Vc + (ulong) kb * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.nChunks == 1) {
        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            if (tiisg == 0) sr[j] = j < nq ? 1.0f / S[jj] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < co.get_capacity(); ++i) {
            if (co.is_valid_element(i)) {
                const auto idx = co.get_multidimensional_index(i);
                const uint j = idx[1];
                if (j < nq) {
                    const uint r = r0 + j;
                    const uint b = r / GQA, h = hk * GQA + (r % GQA);
                    const float g = P[(ulong) b * a.ldp + h * 2 * DH + DH + idx[0]];
                    Out[(ulong) b * a.ldo + h * DH + idx[0]] = half(clamp(co[i] * sr[j] / (1.0f + exp(-g)), -65000.0f, 65000.0f));
                }
            }
        }
        return;
    }

    device float * base = part + (((ulong) hk * a.nChunks + chunk) * rows + r0) * PSZ;
    for (uint jj = 0; jj < ANQ; ++jj) {
        const uint j = jj * ANSG + sgitg;
        if (tiisg == 0 && j < nq) { base[(ulong) j * PSZ] = M[jj]; base[(ulong) j * PSZ + 1] = S[jj]; }
    }
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) base[(ulong) j * PSZ + 4 + idx[0]] = co[i];
        }
    }
}

kernel void d_attn_merge(constant DAttnArgs & a, device const float * part, device const float * P, device half * O,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint rows = FC_B * GQA;
    const uint h = tg.x, b = tg.y;
    const uint hk = h / GQA, j = b * GQA + (h % GQA);
    device const float * base = part + ((ulong) hk * a.nChunks * rows + j) * PSZ;
    const ulong cs = (ulong) rows * PSZ;
    float M = -FLT_MAX / 2;
    for (uint c = 0; c < a.nChunks; ++c) M = max(M, base[c * cs]);
    float S = 0;
    float4 acc[DH / SW / 4];
    for (uint m = 0; m < DH / SW / 4; ++m) acc[m] = 0;
    for (uint c = 0; c < a.nChunks; ++c) {
        device const float * p = base + c * cs;
        const float f = exp(p[0] - M);
        S += f * p[1];
        for (uint m = 0; m < DH / SW / 4; ++m) acc[m] += f * ld4(p + 4 + tis * (DH / SW) + m * 4);
    }
    const float inv = 1.0f / S;
    for (uint m = 0; m < DH / SW / 4; ++m) {
        const uint d = tis * (DH / SW) + m * 4;
        const float4 g = ld4(P + (ulong) b * a.ldp + h * 2 * DH + DH + d);
        const float4 r = acc[m] * inv / (1.0f + exp(-g));
        *(device half4 *) (O + (ulong) b * a.ldo + h * DH + d) = toh4(r);
    }
}

// ---- plain mat-vec fallback (used for Bn = 1, F_T2, or untiled small segments)
struct MvArgs { uint K; uint ldx; uint ldy; uint Bn; };

#ifndef MVR
#define MVR 2
#endif

kernel void d_mv(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * MVR;
    const uint nb = a.K / 32;
    float acc[MVR][BMAX];
    for (uint r = 0; r < MVR; ++r) {
        for (uint b = 0; b < FC_B; ++b) acc[r][b] = 0;
        for (uint u = tis; u < nb; u += SW) {
            float4 w[8];
            unit_w_at(W, r0 + r, a.K, nb, u, w);
            if (FC_B > 1) {
                half4 wh[8];
                for (uint i = 0; i < 8; ++i) wh[i] = half4(w[i]);
                for (uint b = 0; b < FC_B; ++b) {
                    device const half4 * xv = (device const half4 *) (x + (ulong) b * a.ldx) + u * 8;
                    const half4 t0 = wh[0] * xv[0] + wh[1] * xv[1], t1 = wh[2] * xv[2] + wh[3] * xv[3];
                    const half4 t2 = wh[4] * xv[4] + wh[5] * xv[5], t3 = wh[6] * xv[6] + wh[7] * xv[7];
                    const float4 t = float4((t0 + t1) + (t2 + t3));
                    acc[r][b] += t.x + t.y + t.z + t.w;
                }
            } else {
                device const half4 * xv = (device const half4 *) x + u * 8;
                float4 t = 0;
                for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
                acc[r][0] += t.x + t.y + t.z + t.w;
            }
        }
    }
    for (uint b = 0; b < FC_B; ++b)
        for (uint r = 0; r < MVR; ++r) {
            const float v = simd_sum(acc[r][b]);
            if (tis != 0) continue;
            const ulong o = (ulong) b * a.ldy + r0 + r;
            if (FC_MODE == 0) y[o] = v;
            else y[o] += v;
        }
}

// ---- hardware matmul2d decode kernels (buckets 8 and 16, SG = 2 = 64 threads, Split-K via tg.y)

template <uint BDESC, uint SG>
static inline void run_d_mm8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, uint3 tg) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint nb = a.K / 32, per = nb / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb : (u0 + per);
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K + a.K / 16));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor((device signed char *) (base + 2 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (BDESC * M8T) / (32 * SG) * 2;
    float acc[CAP];
    ushort row[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
    }
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * Q8T_UNIT;
        auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor((device signed char *) (t + 2 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
        mm.run(tX, tQ, co);
        device const half * sc = (device const half *) t;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) acc[i] += float(sc[row[i]]) * co[i];
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) co[i] = acc[i];
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mm8_8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                    uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm8<8, 2>(a, W, x, y, tg); }
kernel void d_mm8_16(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm8<16, 2>(a, W, x, y, tg); }

template <uint BDESC, uint SG>
static inline void run_d_mm8s(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, uint3 tg) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint nb16 = a.K / 16, per = nb16 / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb16 : (u0 + per);
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K + a.K / 8));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 16, BDESC>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor((device signed char *) (base + 2 * M8T), extents<int32_t, 16, M8T>(), array<int, 2>({1, 16}));
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (BDESC * M8T) / (32 * SG) * 2;
    float acc[CAP];
    ushort row[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
    }
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * Q8ST_UNIT;
        auto tX = tensor((device half *) x + u * 16, extents<int32_t, 16, BDESC>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor((device signed char *) (t + 2 * M8T), extents<int32_t, 16, M8T>(), array<int, 2>({1, 16}));
        mm.run(tX, tQ, co);
        device const half * sc = (device const half *) t;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) acc[i] += float(sc[row[i]]) * co[i];
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) co[i] = acc[i];
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mm8s_8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm8s<8, 2>(a, W, x, y, tg); }
kernel void d_mm8s_16(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                      uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm8s<16, 2>(a, W, x, y, tg); }

template <uint BDESC, uint SG>
static inline void run_d_mm4(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs, uint3 tg) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint nb = a.K / 32, per = nb / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb : (u0 + per);
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K / 2 + a.K / 8));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor<device uint4b_format, extents<int32_t, 32, M8T>, tensor_inline>((device uchar *) (base + 4 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (BDESC * M8T) / (32 * SG) * 2;
    float acc[CAP];
    ushort row[CAP], tok[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
        tok[i] = min((ushort) co.get_multidimensional_index(i)[1], (ushort) (BDESC - 1));
    }
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * N4L_UNIT;
        auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor<device uint4b_format, extents<int32_t, 32, M8T>, tensor_inline>((device uchar *) (t + 4 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
        mm.run(tX, tQ, co);
        device const half2 * ab = (device const half2 *) t;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) {
            const float2 s = float2(ab[row[i]]);
            acc[i] += s.x * co[i] + s.y * xs[(uint) tok[i] * (FF / 32) + u];
        }
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) co[i] = acc[i];
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mm4_8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                    uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4<8, 2>(a, W, x, y, xs, tg); }
kernel void d_mm4_16(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mm4<16, 2>(a, W, x, y, xs, tg); }

// 4-bit codebook (IQ4_NL / IQ4_XS): unpack 64x32 int8 codes into 2 KB threadgroup memory + hardware matmul2d
template <uint BDESC, uint SG>
static inline void run_d_mm_n4t(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                                uint3 tg, ushort tid, threadgroup int8_t * tq) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint nb = a.K / 32, per = nb / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb : (u0 + per);
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K / 2 + a.K / 16));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor((threadgroup signed char *) tq, extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (BDESC * M8T) / (32 * SG) * 2;
    float acc[CAP];
    ushort row[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
    }
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * N4TL_UNIT;
        if (tid < M8T) {
            device const uchar4 * qp = (device const uchar4 *) (t + 2 * M8T + tid * 16);
            threadgroup char4 * dstq = (threadgroup char4 *) (tq + tid * 32);
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                const uchar4 by = qp[c];
                dstq[c]     = char4(kIQ4NL_i8[by.x & 15u], kIQ4NL_i8[by.y & 15u], kIQ4NL_i8[by.z & 15u], kIQ4NL_i8[by.w & 15u]);
                dstq[4 + c] = char4(kIQ4NL_i8[by.x >> 4],  kIQ4NL_i8[by.y >> 4],  kIQ4NL_i8[by.z >> 4],  kIQ4NL_i8[by.w >> 4]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor((threadgroup signed char *) tq, extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
        mm.run(tX, tQ, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const half * sc = (device const half *) t;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) acc[i] += float(sc[row[i]]) * co[i];
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) co[i] = acc[i];
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mm_n4t_8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tq[M8T * 32];
    run_d_mm_n4t<8, 2>(a, W, x, y, tg, tid, tq);
}
kernel void d_mm_n4t_16(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tq[M8T * 32];
    run_d_mm_n4t<16, 2>(a, W, x, y, tg, tid, tq);
}

// 5-bit (Q5_K): unpack 64x32 unsigned 5-bit ints (0..31) into 2 KB threadgroup int8 + hardware matmul2d
template <uint BDESC, uint SG>
static inline void run_d_mm_n5(constant MvArgs & a, device const uchar * W, device const half * x, device float * y,
                               device const float * xs, uint3 tg, ushort tid, threadgroup int8_t * tq) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint nb = a.K / 32, per = nb / sk, u0 = tg.y * per, u1 = (tg.y + 1 == sk) ? nb : (u0 + per);
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K / 2 + a.K / 4));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor((threadgroup signed char *) tq, extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (BDESC * M8T) / (32 * SG) * 2;
    float acc[CAP];
    ushort row[CAP], tok[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
        tok[i] = min((ushort) co.get_multidimensional_index(i)[1], (ushort) (BDESC - 1));
    }
    for (uint u = u0; u < u1; ++u) {
        device const uchar * t = base + (ulong) u * N5L_UNIT;
        if (tid < M8T) {
            const uint hb = ((device const uint *) (t + 4 * M8T))[tid];
            device const uchar4 * qp = (device const uchar4 *) (t + 8 * M8T + tid * 16);
            threadgroup char4 * dstq = (threadgroup char4 *) (tq + tid * 32);
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                const uint4 by = uint4(qp[c]);
                const uint4 lo = (by & 15u) | (((uint4(hb) >> (c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4);
                const uint4 hi = (by >> 4)  | (((uint4(hb) >> (16 + c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4);
                dstq[c]     = char4(lo);
                dstq[4 + c] = char4(hi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, BDESC>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor((threadgroup signed char *) tq, extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
        mm.run(tX, tQ, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const half2 * ab = (device const half2 *) t;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) {
            const float2 s = float2(ab[row[i]]);
            acc[i] += s.x * co[i] + s.y * xs[(uint) tok[i] * (FF / 32) + u];
        }
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) co[i] = acc[i];
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mm_n5_8(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tq[M8T * 32];
    run_d_mm_n5<8, 2>(a, W, x, y, xs, tg, tid, tq);
}
kernel void d_mm_n5_16(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tq[M8T * 32];
    run_d_mm_n5<16, 2>(a, W, x, y, xs, tg, tid, tq);
}

// Direct FP16 rows (F_H) via hardware matmul2d
template <uint BDESC, uint SG>
static inline void run_d_mmh(constant MvArgs & a, device const half * W, device const half * x, device float * y, uint3 tg) {
    const uint bn = a.Bn & 0xFFFFu, sk = max(1u, a.Bn >> 16);
    const uint m0 = tg.x * M8T;
    const uint kper = ((a.K / 32) / sk) * 32, k0 = tg.y * kper, ks = (tg.y + 1 == sk) ? (a.K - k0) : kper;
    auto tX = tensor((device half *) x + k0, extents<int32_t, dynamic_extent, BDESC>((int) ks), array<int, 2>({1, (int) a.ldx}));
    auto tW = tensor((device half *) (W + (ulong) m0 * a.K + k0), extents<int32_t, dynamic_extent, M8T>((int) ks), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(BDESC, M8T, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<SG>> mm;
    auto co = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    mm.run(tX, tW, co);
    device float * dst = y + (ulong) tg.y * ((ulong) bn * a.ldy) + m0;
    auto tD = tensor(dst, dextents<int32_t, 2>(M8T, (int) bn), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_mmh_8(constant MvArgs & a, device const half * W, device const half * x, device float * y,
                    uint3 tg [[threadgroup_position_in_grid]]) { run_d_mmh<8, 2>(a, W, x, y, tg); }
kernel void d_mmh_16(constant MvArgs & a, device const half * W, device const half * x, device float * y,
                     uint3 tg [[threadgroup_position_in_grid]]) { run_d_mmh<16, 2>(a, W, x, y, tg); }

kernel void d_reduce3(constant ActArgs & a, device const float4 * src, device float4 * dst, uint gid [[thread_position_in_grid]]) {
    if (gid >= a.N) return;
    const ulong s = a.pad0;
    dst[gid] = src[gid] + src[gid + s] + src[gid + 2 * s];
}

kernel void d_xsum(constant MvArgs & a, device const half * x, device float * xs, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.K / 32 || gid.y >= FC_B) return;
    device const half4 * p = (device const half4 *) (x + (ulong) gid.y * a.ldx) + gid.x * 8;
    float4 t = 0;
    for (uint i = 0; i < 8; ++i) t += float4(p[i]);
    xs[gid.y * (FF / 32) + gid.x] = t.x + t.y + t.z + t.w;
}

// GPU argmax + softmax sum-exp reduction for MTP draft head (256 threads x 64 groups -> tiny 64-entry CPU finalize)
struct ArgmaxArgs { uint V; uint nGroups; uint pad0; uint pad1; };
kernel void k_argmax_part(constant ArgmaxArgs & a, device const float * logits,
                          device int * outIdx, device float * outMax, device float * outSum,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smx[8], sz[8];     // sz apart from smx: every thread still reads smx[0] while the sums are written
    threadgroup int   smi[8];
    const uint per = (a.V + a.nGroups - 1) / a.nGroups;
    const uint v0 = tg.x * per, v1 = min(a.V, v0 + per);
    float mx = -INFINITY;
    int mi = 0;
    for (uint i = v0 + tid; i < v1; i += 256) {
        const float v = logits[i];
        if (v > mx) { mx = v; mi = (int) i; }
    }
    for (ushort d = 16; d > 0; d >>= 1) {
        const float ov = simd_shuffle_down(mx, d);
        const int   oi = simd_shuffle_down(mi, d);
        if (ov > mx) { mx = ov; mi = oi; }
    }
    if (lane == 0) { smx[sg] = mx; smi[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float gmx = smx[0]; int gmi = smi[0];
        for (int s = 1; s < 8; ++s) if (smx[s] > gmx) { gmx = smx[s]; gmi = smi[s]; }
        smx[0] = gmx; smi[0] = gmi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmx = smx[0];
    float z = 0.0f;
    for (uint i = v0 + tid; i < v1; i += 256) z += exp(logits[i] - gmx);
    z = simd_sum(z);
    if (lane == 0) sz[sg] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float gz = sz[0] + sz[1] + sz[2] + sz[3] + sz[4] + sz[5] + sz[6] + sz[7];
        outIdx[tg.x] = smi[0];
        outMax[tg.x] = gmx;
        outSum[tg.x] = gz;
    }
}
