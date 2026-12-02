#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstring>
struct Args { uint32_t rows, K, nr, ldx; };
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSString * src = [NSString stringWithContentsOfFile:@"q8.metal" encoding:NSUTF8StringEncoding error:nil];
        NSError * err = nil;
        MTLCompileOptions * opt = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { printf("compile: %s\n", err.description.UTF8String); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        struct Shape { uint32_t rows, K; };
        Shape shapes[2] = { {34816, 5120}, {5120, 17408} };
        const size_t total = (size_t) 6 << 30;
        id<MTLBuffer> W = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
        uint8_t * wp = (uint8_t *) W.contents;
        for (size_t i = 0; i < total; i += 8) { uint64_t v = (i * 0x9E3779B97F4A7C15ull) >> 7; v &= 0x0f0f0f0f0f0f0f0full; memcpy(wp + i, &v, 8); }
        id<MTLBuffer> X = [dev newBufferWithLength:17408 * 4 * 4 options:MTLResourceStorageModeShared];
        for (int i = 0; i < 17408 * 4; ++i) ((float *) X.contents)[i] = 0.001f * (i % 7);
        id<MTLBuffer> XH = [dev newBufferWithLength:17408 * 4 * 2 options:MTLResourceStorageModeShared];
        for (int i = 0; i < 17408 * 4; ++i) ((uint16_t *) XH.contents)[i] = 0x3000;
        id<MTLBuffer> Y = [dev newBufferWithLength:(size_t) 34816 * 4 * 4 * 64 options:MTLResourceStorageModeShared];
        for (int si = 0; si < 2; ++si) for (const char * name : {"mv_s", "mv_h"}) for (uint32_t nr : {1u, 2u, 4u}) for (uint32_t B : {1u, 2u, 3u, 4u}) {
            if (nr == 4 && si == 1) continue;
            Shape s = shapes[si];
            MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
            [cv setConstantValue:&B type:MTLDataTypeUInt atIndex:0];
            [cv setConstantValue:&nr type:MTLDataTypeUInt atIndex:1];
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!ps) { printf("pipeline: %s\n", err.description.UTF8String); return 1; }
            const size_t mbytes = (size_t) s.rows * (s.K + s.K / 16);
            const uint32_t nmat = (uint32_t) (total / mbytes);
            double best = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps];
                for (uint32_t m = 0; m < nmat; ++m) {
                    Args a = { s.rows, s.K, nr, 17408 };
                    [enc setBytes:&a length:sizeof(a) atIndex:0];
                    [enc setBuffer:W offset:m * mbytes atIndex:1];
                    [enc setBuffer:(name[3] == 'h' ? XH : X) offset:0 atIndex:2];
                    [enc setBuffer:Y offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(s.rows / nr, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc endEncoding];
                double t0 = now();
                [cb commit]; [cb waitUntilCompleted];
                double t = now() - t0;
                if (t < best) best = t;
            }
            double gb = (double) mbytes * nmat / 1e9;
            printf("%s rows=%u K=%u nr=%u B=%u: %.1f ms %.2f GB -> %.0f GB/s  (27.5GB model: %.1f ms)\n", name, s.rows, s.K, nr, B, best * 1e3, gb, gb / best, 27.5 / (gb / best) * 1e3);
        }
    }
    return 0;
}
