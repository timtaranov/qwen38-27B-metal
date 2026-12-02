#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstring>
struct GArgs { uint32_t N, M, K, k0, ks, acc, pad0, pad1; };
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSString * src = [NSString stringWithContentsOfFile:@"mm2.metal" encoding:NSUTF8StringEncoding error:nil];
    NSError * err = nil;
    MTLCompileOptions * opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { printf("compile: %s\n", err.description.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    struct Shape { uint32_t N, M, K; };
    std::vector<Shape> shapes = { {4096, 5120, 17408}, {4096, 34816, 5120} };
    for (auto sh : shapes) {
        const uint32_t N = sh.N, M = sh.M, K = sh.K;
        id<MTLBuffer> A = [dev newBufferWithLength:(size_t) M * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> B = [dev newBufferWithLength:(size_t) N * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> C = [dev newBufferWithLength:(size_t) N * M * 4 options:MTLResourceStorageModeShared];
        _Float16 * ap = (_Float16 *) A.contents, * bp = (_Float16 *) B.contents;
        uint32_t s = 1;
        for (size_t i = 0; i < (size_t) M * K; ++i) { s = s * 1664525u + 1013904223u; ap[i] = ((int)(s >> 20) - 2048) / 4096.0f; }
        for (size_t i = 0; i < (size_t) N * K; ++i) { s = s * 1664525u + 1013904223u; bp[i] = ((int)(s >> 20) - 2048) / 2048.0f; }
        memset(C.contents, 0, C.length);
        auto ref = [&](int n, int m) { double r = 0; for (uint32_t k = 0; k < K; ++k) r += (double) bp[(size_t) n * K + k] * (double) ap[(size_t) m * K + k]; return r; };
        struct V { const char * name; int tn, tm, sg; bool t; int slices; };
        std::vector<V> vs = { {"g64", 64, 64, 4, false, 1}, {"g64t", 64, 64, 4, true, 1}, {"g64", 64, 64, 4, false, 2}, {"g64", 64, 64, 4, false, 4}, {"g64", 64, 64, 4, false, 8}, {"g64", 64, 64, 4, false, 16},
            {"g64t", 64, 64, 4, true, 4}, {"g64_8", 64, 64, 8, false, 1}, {"g32_64", 32, 64, 4, false, 1}, {"g64_32", 64, 32, 4, false, 1}, {"g128_64", 128, 64, 8, false, 1}, {"g64_128", 64, 128, 8, false, 1}, {"g128", 128, 128, 16, false, 1}, {"g32", 32, 32, 4, false, 1}, {"g32_2", 32, 32, 2, false, 1}, {"g32", 32, 32, 4, false, 4}, {"g128", 128, 128, 16, false, 4}, {"g64", 64, 64, 4, false, 1} };
        for (auto & v : vs) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:v.name]];
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!ps) { printf("pipeline %s: %s\n", v.name, err.description.UTF8String); continue; }
            double best = 1e9;
            for (int rep = 0; rep < 4; ++rep) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps];
                [enc setBuffer:B offset:0 atIndex:1]; [enc setBuffer:A offset:0 atIndex:2]; [enc setBuffer:C offset:0 atIndex:3];
                for (int sl = 0; sl < v.slices; ++sl) {
                    const uint32_t ks = ((K / v.slices) + 31) & ~31u;
                    const uint32_t k0 = sl * ks;
                    GArgs a = { N, M, K, k0, std::min(ks, K - k0), sl > 0 ? 1u : 0u, 0, 0 };
                    [enc setBytes:&a length:sizeof(a) atIndex:0];
                    size_t gm = (M + v.tm - 1) / v.tm, gn = (N + v.tn - 1) / v.tn;
                    [enc dispatchThreadgroups:(v.t ? MTLSizeMake(gn, gm, 1) : MTLSizeMake(gm, gn, 1)) threadsPerThreadgroup:MTLSizeMake(32 * v.sg, 1, 1)];
                }
                [enc endEncoding];
                double t0 = now(); [cb commit]; [cb waitUntilCompleted]; double t = now() - t0;
                if (t < best) best = t;
            }
            double c1 = ((float *) C.contents)[(size_t) 37 * M + 4099];
            printf("N=%u M=%u K=%u %-8s slices=%-2d %.1f ms -> %.1f TFLOPS  (chk %.3f/%.3f)\n", N, M, K, v.name, v.slices, best * 1e3, 2.0 * N * M * K / best / 1e12, c1, ref(37, 4099));
        }
    }
} return 0; }
