#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct GArgs { uint N; uint M; uint K; uint k0; uint ks; uint acc; uint pad0; uint pad1; };
// C[n, m] = sum_k B[n, k] * A[m, k] over k in [k0, k0 + ks)
#define GEMM(NAME, TN, TM, SG, NX, MX) \
kernel void NAME(constant GArgs & a, device const half * Bp, device const half * Ap, device float * Cp, \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
    const int n0 = tg.NX * TN, m0 = tg.MX * TM; \
    const int K = a.K, ks = a.ks; \
    const int tn = min((int) TN, (int) a.N - n0), tm = min((int) TM, (int) a.M - m0); \
    auto tB = tensor((device half *) Bp + (ulong) n0 * K + a.k0, dextents<int32_t, 2>(ks, tn), array<int, 2>({1, K})); \
    auto tA = tensor((device half *) Ap + (ulong) m0 * K + a.k0, dextents<int32_t, 2>(ks, tm), array<int, 2>({1, K})); \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TN, TM, static_cast<int>(dynamic_extent), false, true, false, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<SG>> mm; \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>(); \
    auto tD = tensor(Cp + (ulong) n0 * a.M + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.M})); \
    if (a.acc) { cT.load(tD); } else { for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f; } \
    mm.run(tB, tA, cT); \
    cT.store(tD); \
}
GEMM(g64, 64, 64, 4, y, x)
GEMM(g64t, 64, 64, 4, x, y)
GEMM(g64_8, 64, 64, 8, y, x)
GEMM(g32_64, 32, 64, 4, y, x)
GEMM(g64_32, 64, 32, 4, y, x)
GEMM(g128_64, 128, 64, 8, y, x)
GEMM(g64_128, 64, 128, 8, y, x)
GEMM(g128, 128, 128, 16, y, x)
GEMM(g32, 32, 32, 4, y, x)
GEMM(g32_2, 32, 32, 2, y, x)
