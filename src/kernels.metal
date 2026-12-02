// Metal kernels for the Qwen3.8-27B engine.
// Model dimensions are injected as preprocessor macros by the host (see engine.mm):
//   D (5120)  FF (17408)  NH (24)  NKV (4)  DH (256)  GKH (16)  GVH (48)  DS (128)  NCONV (4)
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
#define HSLOTS 16                  // slots of the per-layer position rings (power of two)
#define BMAX 4                     // max tokens per generation pass

// all float4 accesses are 16-byte aligned by construction (row lengths and offsets are multiples of 4 floats)
static inline float4 ld4(device const float * p) { return *(device const float4 *) p; }
static inline void st4(device float * p, float4 v) { *(device float4 *) p = v; }
static inline float4 silu4(float4 x) { return x / (1.0f + exp(-x)); }
static inline float silu1(float x) { return x / (1.0f + exp(-x)); }

// ------------------------------------------------------------------------------------------------
// weight conversion
// ------------------------------------------------------------------------------------------------

// Function constants (generation kernels and the format readers): loop counts and formats are compiled in.
constant uint FC_B [[function_constant(0)]];      // tokens in the pass
constant uint FC_MODE [[function_constant(1)]];   // mat-vec epilogue: 0 store, 1 add, 3 silu(gate) * up -> half
constant uint FC_FMT [[function_constant(2)]];    // weight row format (weights.h)

// Row formats: a row of K weights is [per-unit headers][codes], a unit being 32 weights (see weights.h).
#define F_H 0      // K halves
#define F_Q8 1     // K/32 half scales, K int8
#define F_N4 2     // K/32 x (half a, half b), K nibbles: w = a * n + b
#define F_N4T 3    // same layout: w = a * kIQ4NL[n]
#define F_N5 4     // K/32 x (a, b), K/32 uints of high bits, K nibbles: w = a * n + b
#define F_T2 5     // K/64 half scales, K 2-bit codes: w = s * (c - 1)
#define F_Q8S 6    // K/16 half scales, K int8

constant float kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline uint fmt_row_bytes(const uint K) {
    if (FC_FMT == F_H) return K * 2;
    if (FC_FMT == F_Q8) return K + K / 16;
    if (FC_FMT == F_N5) return K / 2 + K / 4;
    if (FC_FMT == F_T2) return K / 4 + K / 32;
    if (FC_FMT == F_Q8S) return K + K / 8;
    return K / 2 + K / 8;
}

// the 32 weights of unit u of a row (nb = K / 32 units) as 8 float4
static inline void unit_w(device const uchar * row, const uint nb, const uint u, thread float4 * w) {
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
                w[c] = float4(kIQ4NL[lo.x], kIQ4NL[lo.y], kIQ4NL[lo.z], kIQ4NL[lo.w]) * ab.x;
                w[4 + c] = float4(kIQ4NL[hi.x], kIQ4NL[hi.y], kIQ4NL[hi.z], kIQ4NL[hi.w]) * ab.x;
            } else {
                w[c] = float4(lo) * ab.x + ab.y;
                w[4 + c] = float4(hi) * ab.x + ab.y;
            }
        }
    }
}

struct QArgs { uint rows; uint K; uint rowBytes; uint pad; };

// Hadamard-folded weights (GGUF "prism.hadamard"): a matrix is stored as W D H with D a +-1 diagonal and H the
// normalized Walsh-Hadamard transform of 1024-element blocks, so its input must be x -> H (D x).  In place on N
// half rows lds apart; one SIMD group per (block, row), thread t holding elements 32 t .. 32 t + 31.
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
    for (uint i = 0; i < 8; ++i) p[i] = half4(clamp(w[i] * 0.03125f, -65000.0f, 65000.0f));
}

// rows of any format -> FP16 rows (prompt processing weights).  One thread per unit; source row r goes to
// destination row dstRow0 + r * dstStep.
struct XArgs { uint rows; uint K; uint dstRow0; uint dstStep; };

kernel void k_expand(constant XArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nb = a.K / 32;
    if (gid.x >= nb || gid.y >= a.rows) return;
    float4 w[8];
    unit_w(src + (ulong) gid.y * fmt_row_bytes(a.K), nb, gid.x, w);
    device half4 * o = (device half4 *) (dst + (ulong) (a.dstRow0 + gid.y * a.dstStep) * a.K + gid.x * 32);
    for (uint i = 0; i < 8; ++i) o[i] = half4(w[i]);
}

// FP16 rows -> 8-bit rows (draft copy of the output head)
kernel void k_f16_to_q8(constant QArgs & a, device const half * src, device uchar * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nb = a.K / 32;
    if (gid.x >= nb || gid.y >= a.rows) return;
    device const half4 * w = (device const half4 *) (src + (ulong) gid.y * a.K + gid.x * 32);
    float4 m = 0;
    for (uint i = 0; i < 8; ++i) m = max(m, abs(float4(w[i])));
    const float mx = max(max(m.x, m.y), max(m.z, m.w));
    device uchar * row = dst + (ulong) gid.y * a.rowBytes;
    const half hs = half(mx / 127.0f);
    ((device half *) row)[gid.x] = hs;
    const float sc = float(hs);
    const float inv = sc > 0 ? 1.0f / sc : 0.0f;
    device packed_char4 * q = (device packed_char4 *) (row + nb * 2 + gid.x * 32);
    for (uint i = 0; i < 8; ++i) q[i] = char4(clamp(round(float4(w[i]) * inv), -127.0f, 127.0f));
}

// ------------------------------------------------------------------------------------------------
// GEMM (prompt processing): C[n, m] = sum_k B[n, k] * A[m, k]
// ------------------------------------------------------------------------------------------------

struct GemmArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint pad0; uint pad1; uint pad2; };

#define TILE 64
#define GEMM_KERNEL(NAME, TB, TA, TC, NX, MX) \
kernel void NAME(constant GemmArgs & a, device const TB * Bp, device const TA * Ap, device TC * Cp, \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
    const int n0 = tg.NX * TILE, m0 = tg.MX * TILE; \
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0); \
    auto tB = tensor((device TB *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb})); \
    auto tA = tensor((device TA *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K})); \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, false, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm; \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), TC>(); \
    mm.run(tB, tA, cT); \
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc})); \
    cT.store(tD); \
}

// grid x (fastest) walks the weight tiles, so neighbouring threadgroups share the activation tile
GEMM_KERNEL(k_gemm_hh_f, half, half, float, y, x)

// K-sliced variant for a long inner dimension: one dispatch per slice [k0, k0 + ks), accumulating into C
// (slices keep the operand tiles small enough to stay cached; 58 vs 38 TFLOPS at K = 17408)
struct GemmSArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint k0; uint ks; uint acc; };

kernel void k_gemm_hh_f_s(constant GemmSArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                          uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * TILE, m0 = tg.x * TILE;
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb + a.k0, dextents<int32_t, 2>((int) a.ks, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K + a.k0, dextents<int32_t, 2>((int) a.ks, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, false,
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
// per-token kernels shared by prompt processing (N = batch) and generation (N <= BMAX)
// ------------------------------------------------------------------------------------------------

// cur += add (optional); out = rmsnorm(cur) * w as half (and optionally f32).  One SIMD group per token.
struct NormArgs { uint N; float eps; uint hasAdd; uint wantF; uint ldo; uint pad0; uint pad1; uint pad2; };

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

// delta-net gates.  P row holds [.. | beta (GVH) | alpha (GVH)] at a.col; GB slot = [decay (GVH) | beta (GVH)]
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

// delta-net input: causal depthwise convolution over the raw q|k|v projections, SiLU, L2 norm of q / k heads.
// One SIMD group per (128-channel group, token).  Inputs before the batch come from the position ring.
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

// remember the raw q|k|v projections of the last positions (convolution history)
struct HistArgs { uint N; uint pos0; uint ldp; uint n0; };

kernel void k_hist_store(constant HistArgs & a, device const float * P, device float * hist, uint2 gid [[thread_position_in_grid]]) {
    const uint n = a.n0 + gid.y;
    if (gid.x >= GC / 4 || n >= a.N) return;
    st4(hist + (ulong) ((a.pos0 + n) & (HSLOTS - 1)) * GC + gid.x * 4, ld4(P + (ulong) n * a.ldp + gid.x * 4));
}

// gated delta rule.  One SIMD group per (GCOL state columns, value head h); the 128 state elements of a
// column live in registers (one float4 per thread and column).  Per step:
//   s *= decay;  delta = (v_j - <s, k>) * beta;  s += k * delta;  out_j = <s, q> * scale
// Steps read slot (slot0 + t) & mask; the state is written back after `storeAfter` steps (steps past it
// are speculative) and outputs start at step `outFrom`.  `snapAfter` (0 = off) copies the state after that
// many steps to `snap` (prompt-cache checkpoint inside a batch).
struct GdnArgs { uint nSteps; uint slot0; uint mask; uint storeAfter; uint outFrom; uint ldo; float scale; uint snapAfter; };

#ifndef GCOL
#define GCOL 8                     // state columns per SIMD group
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

// delta-net output: rmsnorm per head * w * silu(z) -> half.  One SIMD group per (head, token).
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
    // grouped head order (Hadamard-folded ssm_out): value head k + GKH r goes to slot r + (GVH / GKH) k
    const uint slot = a.grouped ? h / GKH + (GVH / GKH) * (h % GKH) : h;
    device half * d = outH + (ulong) n * a.ldo + slot * DS + tis * 4;
    d[0] = half(y.x); d[1] = half(y.y); d[2] = half(y.z); d[3] = half(y.w);
}

// FFN activation: H rows hold interleaved (gate, up) pairs; A = silu(gate) * up
struct ActArgs { uint N; uint asHalf; uint pad1; uint pad2; };

kernel void k_act(constant ActArgs & a, device const float * H, device float * A, device half * Ah, uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x >= FF / 4) return;
    device const float * h = H + (ulong) gid.y * 2 * FF + gid.x * 8;
    const float4 g = float4(h[0], h[2], h[4], h[6]), u = float4(h[1], h[3], h[5], h[7]);
    const float4 y = silu4(g) * u;
    if (a.asHalf) ((device half4 *) (Ah + (ulong) gid.y * FF))[gid.x] = half4(clamp(y, -65000.0f, 65000.0f));
    else st4(A + (ulong) gid.y * FF + gid.x * 4, y);
}

// attention inputs.  P row = [per head (q DH | gate DH) x NH | k DKV | v DKV].
// One SIMD group per (unit, token): units 0..NH-1 = query heads, then NKV key heads, then NKV value heads.
// Q and K: rmsnorm * w, rotary embedding on the first 64 dims (pairs i, i + 32); each thread holds
// dims {tis + 32 m}, so a rotary pair is thread-local.  rope[n] = 32 x (cos, sin).
// Q is stored pre-scaled, grouped by KV head: QG[hk][n][g][DH].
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
// attention (prompt processing): flash attention on Metal Performance Primitives matmul.
// One threadgroup (8 SIMD groups) per (32-query tile, head).  Per key tile: S = Q*K^T into threadgroup
// memory, online softmax per row across one SIMD group, P*V accumulated in a cooperative tensor.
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
    auto ts = tensor(ss, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));
    auto tp = tensor(sp, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, dextents<int32_t, 2>(DH, AC), array<int, 2>({1, DKV}));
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
            auto tk = tensor((device half *) Kc + (ulong) kb * DKV + hk * DH, dextents<int32_t, 2>(DH, AC), array<int, 2>({1, DKV}));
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
            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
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
            auto tv = tensor((device half *) Vc + (ulong) kb * DKV + hk * DH, dextents<int32_t, 2>(DH, AC), array<int, 2>({1, DKV}));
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
// generation path (1..BMAX tokens per pass).  Loop counts are function constants so that everything
// unrolls into registers.
// ================================================================================================

// ---- attention over the cache, split over key chunks.  One threadgroup per (chunk, KV head) handles all
// FC_B * GQA query rows that share the KV head; rows of token b see keys <= pos0 + b.
// Partial per row: [max, sum, 0, 0, acc (DH)], merged by d_attn_merge.
#define PSZ (DH + 4)
struct DAttnArgs { uint pos0; uint nChunks; uint chunkKeys; uint ldp; uint ldo; uint pad0; uint pad1; uint pad2; };

kernel void d_attn_chunk(constant DAttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                         device float * part,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                         ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ss[AQ * AC];
    threadgroup half sp[AQ * AC];
    threadgroup float sr[AQ];
    threadgroup int sf[1];

    const uint chunk = tg.x, hk = tg.y;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nq = FC_B * GQA;
    const uint pLast = a.pos0 + FC_B - 1;

    float M[ANQ], S[ANQ];
    for (uint jj = 0; jj < ANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + (ulong) hk * FC_B * (GQA * DH), dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, DH}));
    auto ts = tensor(ss, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));
    auto tp = tensor(sp, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, dextents<int32_t, 2>(DH, AC), array<int, 2>({1, DKV}));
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
            auto tk = tensor((device half *) Kc + (ulong) kb * DKV + hk * DH, dextents<int32_t, 2>(DH, AC), array<int, 2>({1, DKV}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            const uint p = a.pos0 + j / GQA;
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
            auto tv = tensor((device half *) Vc + (ulong) kb * DKV + hk * DH, dextents<int32_t, 2>(DH, AC), array<int, 2>({1, DKV}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * base = part + ((ulong) hk * a.nChunks + chunk) * AQ * PSZ;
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

// merge the chunk partials of one (token, head) row, normalize, apply the output gate.  One SIMD group per row.
kernel void d_attn_merge(constant DAttnArgs & a, device const float * part, device const float * P, device half * O,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, b = tg.y;
    const uint hk = h / GQA, j = b * GQA + (h % GQA);
    device const float * base = part + (ulong) hk * a.nChunks * AQ * PSZ + (ulong) j * PSZ;
    const ulong cs = (ulong) AQ * PSZ;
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
        device half * oo = O + (ulong) b * a.ldo + h * DH + d;
        oo[0] = half(r.x); oo[1] = half(r.y); oo[2] = half(r.z); oo[3] = half(r.w);
    }
}

// ---- wide rmsnorm: one threadgroup of D/8 threads, each owning 8 elements of every token
#define NTW (D / 8)
#define NTSG (NTW / SW)

struct DNormArgs { uint lds; uint ldo; uint wantF; float eps; };

kernel void d_norm(constant DNormArgs & a, device const float * src, device const float * w, device half * outH, device float * outF,
                   ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[NTSG * BMAX];
    threadgroup float tot[BMAX];
    const uint i = ti * 8;
    float4 x[BMAX][2];
    for (uint b = 0; b < FC_B; ++b) {
        x[b][0] = ld4(src + (ulong) b * a.lds + i);
        x[b][1] = ld4(src + (ulong) b * a.lds + i + 4);
        const float s = simd_sum(dot(x[b][0], x[b][0]) + dot(x[b][1], x[b][1]));
        if (tis == 0) part[sg * BMAX + b] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && tis < FC_B) {
        float t = 0;
        for (uint g = 0; g < NTSG; ++g) t += part[g * BMAX + tis];
        tot[tis] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 w0 = ld4(w + i), w1 = ld4(w + i + 4);
    for (uint b = 0; b < FC_B; ++b) {
        const float inv = 1.0f / sqrt(tot[b] / D + a.eps);
        const float4 y0 = x[b][0] * inv * w0, y1 = x[b][1] * inv * w1;
        device half4 * o = (device half4 *) (outH + (ulong) b * a.ldo + i);
        o[0] = half4(y0); o[1] = half4(y1);
        if (a.wantF) { st4(outF + (ulong) b * D + i, y0); st4(outF + (ulong) b * D + i + 4, y1); }
    }
}

// ---- mat-vec with FC_B right-hand sides; weight rows in format FC_FMT, x rows are halves, ldx apart.
// One SIMD group per 2 weight rows.
//   FC_MODE 0: y[b * ldy + r]  = <w_r, x_b>
//   FC_MODE 1: y[b * ldy + r] += <w_r, x_b>
//   FC_MODE 3: yh[b * ldy + r] = silu(y[b * ldy + r]) * <w_r, x_b>      (y holds the gate projection)
struct MvArgs { uint K; uint ldx; uint ldy; uint pad; };

#ifndef MVR
#define MVR 2                      // weight rows per SIMD group
#endif

// (The right-hand sides are read from memory inside the row loop on purpose: holding FC_B x 32 of them in
// registers next to the decoded weights spills, which is an order of magnitude slower.)
kernel void d_mv(constant MvArgs & a, device const uchar * W, device const half * x, device float * y, device half * yh,
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * MVR;
    const uint rowBytes = fmt_row_bytes(a.K);
    const uint nb = a.K / 32;
    float acc[MVR][BMAX];
    for (uint r = 0; r < MVR; ++r) {
        device const uchar * row = W + (ulong) (r0 + r) * rowBytes;
        for (uint b = 0; b < FC_B; ++b) acc[r][b] = 0;
        for (uint u = tis; u < nb; u += SW) {
            float4 w[8];
            unit_w(row, nb, u, w);
            if (FC_B > 1) {
                // Several right-hand sides: multiply in half precision, 8 products per sum, and
                // accumulate in float.  This is where a drafted pass spends its extra time, and
                // half products run markedly faster.  With one right-hand side the weights are
                // the cost and float is as fast.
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
            else if (FC_MODE == 1) y[o] += v;
            else yh[o] = half(clamp(silu1(y[o]) * v, -65000.0f, 65000.0f));
        }
}
