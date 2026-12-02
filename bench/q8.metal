#include <metal_stdlib>
using namespace metal;
struct Args { uint rows; uint K; uint nr; uint ldx; };
constant uint FC_B [[function_constant(0)]];
constant uint FC_NR [[function_constant(1)]];

// rows: [K/32 half scales][K int8].  One SIMD group per FC_NR rows, threads stride over 32-weight blocks.
kernel void mv_s(constant Args & a, device const uchar * W, device const float * x, device float * y,
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_simdgroup]]) {
    const uint r0 = tg.x * FC_NR;
    const uint rowBytes = a.K + a.K / 16;
    const uint nb = a.K / 32;
    for (uint r = 0; r < FC_NR; ++r) {
        device const uchar * row = W + (ulong) (r0 + r) * rowBytes;
        device const half * sc = (device const half *) row;
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 2);
        float acc[4] = {0, 0, 0, 0};
        for (uint u = tis; u < nb; u += 32) {
            float4 w[8];
            for (uint i = 0; i < 8; ++i) w[i] = float4(char4(q[u * 8 + i]));
            const float s = float(sc[u]);
            for (uint b = 0; b < FC_B; ++b) {
                device const float4 * xv = (device const float4 *) (x + b * a.ldx) + u * 8;
                float4 t = 0;
                for (uint i = 0; i < 8; ++i) t += w[i] * xv[i];
                acc[b] += (t.x + t.y + t.z + t.w) * s;
            }
        }
        for (uint b = 0; b < FC_B; ++b) {
            const float v = simd_sum(acc[b]);
            if (tis == 0) y[(ulong) b * a.rows + r0 + r] = v;
        }
    }
}

// same, x stored as half
kernel void mv_h(constant Args & a, device const uchar * W, device const half * x, device float * y,
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_simdgroup]]) {
    const uint r0 = tg.x * FC_NR;
    const uint rowBytes = a.K + a.K / 16;
    const uint nb = a.K / 32;
    for (uint r = 0; r < FC_NR; ++r) {
        device const uchar * row = W + (ulong) (r0 + r) * rowBytes;
        device const half * sc = (device const half *) row;
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 2);
        float acc[4] = {0, 0, 0, 0};
        for (uint u = tis; u < nb; u += 32) {
            float4 w[8];
            for (uint i = 0; i < 8; ++i) w[i] = float4(char4(q[u * 8 + i]));
            const float s = float(sc[u]);
            for (uint b = 0; b < FC_B; ++b) {
                device const half4 * xv = (device const half4 *) (x + b * a.ldx) + u * 8;
                float4 t = 0;
                for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
                acc[b] += (t.x + t.y + t.z + t.w) * s;
            }
        }
        for (uint b = 0; b < FC_B; ++b) {
            const float v = simd_sum(acc[b]);
            if (tis == 0) y[(ulong) b * a.rows + r0 + r] = v;
        }
    }
}
